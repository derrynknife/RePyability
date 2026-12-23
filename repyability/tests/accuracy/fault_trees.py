"""Fault trees: every state of the events counted, by what the gates' words
say, and trees with published numbers.

A tree of ``n`` events has ``2 ** n`` states, each a set of events that
have occurred. ``Counted`` goes through them all, so what it adds up is
never less than nothing and nothing cancels: each right answer has a
double's digits, however small it is. Trees whose events are repaired are
followed from state to state (``chain.Chain``).
"""

import functools
import itertools
import math

import mpmath
import numpy as np
import surpyval as surv
from scipy.optimize import brentq
from scipy.special import gamma, gammainc, gammaincc, gammaln, ndtr, ndtri

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    FaultTree,
    Network,
    RepairableRBD,
    error_factor,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.standard import Answer, drawn, problem

NASA = (
    "published: M. Stamatelatos, W. Vesely and others, Fault Tree Handbook "
    "with Aerospace Applications, version 1.1, NASA, August 2002, "
)


# -- counting ----------------------------------------------------------------


def occurs(gates, name, happened) -> bool:
    """Whether the gate or event ``name`` occurs when the events
    ``happened`` have."""
    if name not in gates:
        return name in happened
    kind, *votes, inputs = gates[name]
    count = sum(occurs(gates, i, happened) for i in inputs)
    return {
        "or": count >= 1,
        "and": count == len(inputs),
        "vote": bool(votes) and count >= votes[0],
        "not": count == 0,
    }[kind]


class Counted:
    """The states of a tree's events in which the top event occurs."""

    def __init__(self, gates, top, events):
        self.events = list(events)
        self.states = [
            frozenset(itertools.compress(self.events, taken))
            for taken in itertools.product((0, 1), repeat=len(self.events))
        ]
        self.brings = {s for s in self.states if occurs(gates, top, s)}

    def total(self, states, q, p, but=()) -> np.ndarray:
        """The probability of ``states``, the events but those ``but``
        occurring with chances ``q`` and not with ``p``."""
        events = [e for e in self.events if e not in but]
        return sum(
            (
                math.prod(q[e] if e in state else p[e] for e in events)
                for state in states
            ),
            np.zeros_like(q[self.events[0]]),
        )

    def chance(self, q, p) -> np.ndarray:
        """The top event's probability."""
        return self.total(self.brings, q, p)

    def none(self, q, p) -> np.ndarray:
        """The probability that it does not occur."""
        return self.total(set(self.states) - self.brings, q, p)

    def given(self, q, p, held) -> np.ndarray:
        """The top event's probability with each event of ``held`` said to
        have occurred or not."""
        return self.total(
            (s for s in self.brings if all((e in s) == held[e] for e in held)),
            q,
            p,
            but=held,
        )

    def pivotal(self, q, p, event) -> np.ndarray:
        """The probability that the top event waits for ``event`` alone: it
        occurs if the event does and not if it does not. (In a tree
        without NOT gates, whose events can only help it occur.)"""
        return self.total(
            (
                s
                for s in self.states
                if event not in s
                and s not in self.brings
                and s | {event} in self.brings
            ),
            q,
            p,
            but=(event,),
        )

    def cut_sets(self) -> list:
        """The sets of events that bring the top event about and would not
        with any one of them left out."""
        return [
            s
            for s in self.brings
            if not any(s - {e} in self.brings for e in s)
        ]

    def path_sets(self) -> list:
        """The sets of events that keep the top event away while none of
        them occurs, and would not with any one of them left out."""
        every = frozenset(self.events)
        keeps = {every - s for s in self.states if s not in self.brings}
        return [s for s in keeps if not any(s - {e} in keeps for e in s)]

    def one_of(self, sets, q, p) -> np.ndarray:
        """The probability that every event of one of ``sets`` has
        occurred."""
        held = (s for s in self.states if any(c <= s for c in sets))
        return self.total(held, q, p)


def random_tree(rng, n=6):
    """A tree of ``n`` events drawn at random: four gates of two to four
    events each (so that some events are in several), two gates over
    those, and the top over the two and whatever is left."""
    events = [f"e{i}" for i in range(n)]

    def gate(inputs):
        kind = rng.choice(["or", "and", "vote"])
        if kind == "vote" and len(inputs) > 2:
            return ("vote", int(rng.integers(2, len(inputs))), inputs)
        return (str(kind) if kind != "vote" else "or", inputs)

    gates = {}
    for i in range(4):
        size = int(rng.integers(2, 5))
        chosen = rng.choice(n, size=size, replace=False)
        gates[f"g{i}"] = gate([events[j] for j in chosen])
    gates["left"] = gate(["g0", "g1"])
    gates["right"] = gate(["g2", "g3"])
    used = {i for *_, inputs in gates.values() for i in inputs}
    gates["top"] = gate(["left", "right"] + sorted(set(events) - used))
    return gates, events


def some_chances(rng, events) -> dict:
    """A probability of having occurred for each of ``events``, from 1e-6
    to 0.5."""
    return {
        e: np.float64(10 ** rng.uniform(-6, np.log10(0.5))) for e in events
    }


def the_rest(q) -> dict:
    return {e: 1 - x for e, x in q.items()}


def differing(some, others) -> int:
    """How many sets are in one of two lists and not in the other."""
    assert len(set(some)) == len(some)
    return len(set(some) ^ set(others))


# -- published trees ---------------------------------------------------------


@problem(
    NASA + "pages 124-126 (the pressure tank: Figure 10-14, Table 10-1 and "
    "its cut sets), the top event's probability counted"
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
    yield from _published(gates, "E1", q, printed)


@problem(
    NASA + "pages 134-137 (the monopropellant propulsion system: Table "
    "11-2 and its cut sets), the top event's probability counted"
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
    yield from _published(gates, "G1", q, printed)


def _published(gates, top, q, printed):
    """A tree's cut sets against those ``printed`` with their
    probabilities, and its top event against every state of its events."""
    tree = FaultTree(gates, q)
    ranked = {c.events: c for c in tree.ranked_cut_sets()}
    q = {e: np.float64(x) for e, x in q.items()}
    chance = Counted(gates, top, q).chance(q, the_rest(q))
    yield Answer("FaultTree.minimal_cut_sets", differing(ranked, printed), 0)
    yield Answer(
        "FaultTree.ranked_cut_sets probability",
        [ranked[c].probability for c in printed],
        list(printed.values()),
    )
    yield Answer(
        "FaultTree.ranked_cut_sets share",
        [ranked[c].share for c in printed],
        [p / chance for p in printed.values()],
    )
    yield Answer(
        "FaultTree.top_event_probability", tree.top_event_probability(), chance
    )


# -- probabilities and cut sets ----------------------------------------------


@drawn("every state counted")
def a_tree_of_repeated_events(rng):
    """Six events in seven gates, with probabilities from 1e-6 to 0.5:
    the probability of every gate, and the cut sets, all of them, the
    small ones and the most likely."""
    gates, events = random_tree(rng)
    q = some_chances(rng, events)
    p = the_rest(q)
    tree = FaultTree(gates, q)
    counted = {gate: Counted(gates, gate, events) for gate in gates}
    top = counted["top"].chance(q, p)
    yield Answer(
        "FaultTree.top_event_probability", tree.top_event_probability(), top
    )
    given = tree.gate_probabilities()
    yield Answer(
        "FaultTree.gate_probabilities",
        [given[gate] for gate in gates],
        [counted[gate].chance(q, p) for gate in gates],
    )
    sets = counted["top"].cut_sets()
    yield Answer(
        "FaultTree.minimal_cut_sets",
        [
            differing(tree.minimal_cut_sets(), sets),
            differing(
                tree.minimal_cut_sets(max_order=2),
                [c for c in sets if len(c) <= 2],
            ),
        ],
        0,
    )
    chance = {c: math.prod(q[e] for e in c) for c in sets}
    ranked = tree.ranked_cut_sets(count=4)
    yield Answer(
        "FaultTree.ranked_cut_sets probability",
        [c.probability for c in ranked],
        sorted(chance.values(), reverse=True)[:4],
    )
    yield Answer(
        "FaultTree.ranked_cut_sets share",
        [c.share for c in ranked],
        [chance[c.events] / top for c in ranked],
    )


@drawn("every state of the causes counted")
def a_tree_with_a_shared_cause(rng):
    """Three of a tree's six events fail together too, from one shared
    cause (a beta factor, of their probability or of their rate): the
    probability of every gate and of each cut set."""
    gates, events = random_tree(rng)
    q = some_chances(rng, events)
    members = [events[i] for i in rng.choice(6, size=3, replace=False)]
    q |= dict.fromkeys(members, q[members[0]])
    beta = rng.uniform(0.01, 0.5)
    basis = str(rng.choice(["probability", "rate"]))
    tree = FaultTree(
        gates,
        q,
        ccf_groups=[CCFGroup(members, BetaFactor(beta, basis=basis))],
    )
    # Written out: a member has failed on its own or with the others.
    one = q[members[0]]
    if basis == "probability":
        own, shared = (1 - beta) * one, beta * one
    else:
        own = -np.expm1((1 - beta) * np.log1p(-one))
        shared = -np.expm1(beta * np.log1p(-one))
    causes = {e: x for e, x in q.items() if e not in members}
    causes |= {(e, "own"): own for e in members} | {"shared": shared}
    written = {m: ("or", [(m, "own"), "shared"]) for m in members}
    p = the_rest(causes)

    def chance(gate, more=()):
        return Counted(
            {**gates, **written, **dict(more)}, gate, causes
        ).chance(causes, p)

    given = tree.gate_probabilities()
    top = chance("top")
    yield Answer(
        "FaultTree.top_event_probability", tree.top_event_probability(), top
    )
    yield Answer(
        "FaultTree.gate_probabilities",
        [given[gate] for gate in gates],
        [chance(gate) for gate in gates],
    )
    ranked = tree.ranked_cut_sets()
    together = [
        chance("all of it", {"all of it": ("and", list(c.events))}.items())
        for c in ranked
    ]
    yield Answer(
        "FaultTree.ranked_cut_sets probability",
        [c.probability for c in ranked],
        together,
    )
    yield Answer(
        "FaultTree.ranked_cut_sets share",
        [c.share for c in ranked],
        [x / top for x in together],
    )


@drawn("every state of the causes counted")
def a_group_of_three(rng):
    """Three of a tree's six events fail together too, any two of them or
    all three, in each of the ways a model of several letters splits their
    probability: the top event's probability, and the members' importance."""
    gates, events = random_tree(rng)
    q = some_chances(rng, events)
    members = [events[i] for i in rng.choice(6, size=3, replace=False)]
    one = q[members[0]]
    q |= dict.fromkeys(members, one)
    kind = str(rng.choice(["letters", "staggered", "non-staggered"]))
    if kind == "letters":
        beta, gamma = rng.uniform(0.01, 0.5, 2)
        shares = {2: beta * (1 - gamma) / 2, 3: beta * gamma, 1: 1 - beta}
        make = functools.partial(MGL, beta, gamma)
    else:
        alphas = rng.dirichlet([20, 2, 1])
        staggered = kind == "staggered"
        # Each set of k: alpha_k over the sets a member is in, or k of
        # them to the mean number a failure event fails.
        fails = 1 if staggered else sum(k * alphas[k - 1] for k in (1, 2, 3))
        shares = {
            k: (1 if staggered else k)
            * alphas[k - 1]
            / math.comb(2, k - 1)
            / fails
            for k in (1, 2, 3)
        }
        make = functools.partial(AlphaFactor, list(alphas), testing=kind)
    how = str(rng.choice(["exclusive", "independent", "rate"]))
    model = make(basis="rate") if how == "rate" else make(shocks=how)
    tree = FaultTree(gates, q, ccf_groups=[CCFGroup(members, model)])
    sets = [
        frozenset(s)
        for k in (2, 3)
        for s in itertools.combinations(members, k)
    ]
    if how == "rate":
        chance = {k: -np.expm1(x * np.log1p(-one)) for k, x in shares.items()}
    else:
        chance = {k: x * one for k, x in shares.items()}
    counted = Counted(gates, "top", events)
    others = [e for e in events if e not in members]
    top = dict.fromkeys([None, *members], 0.0)
    has = dict.fromkeys(members, 0.0)
    # Every way the shared causes can strike, and the members fail alone.
    for struck in itertools.product((0, 1), repeat=len(sets)):
        hit = [s for s, x in zip(sets, struck) if x]
        if how == "exclusive":
            if len(hit) > 1:
                continue
            weight = (
                chance[len(hit[0])] if hit else 1 - 3 * chance[2] - chance[3]
            )
        else:
            weight = math.prod(
                chance[len(s)] if x else 1 - chance[len(s)]
                for s, x in zip(sets, struck)
            )
        failed = frozenset().union(*hit)
        given = {e: 1.0 if e in failed else chance[1] for e in members}
        given |= {e: q[e] for e in others}
        given = {e: np.float64(x) for e, x in given.items()}
        rest = the_rest(given)
        top[None] += weight * counted.chance(given, rest)
        for e in members:
            has[e] += weight * given[e]
            top[e] += weight * given[e] * counted.given(given, rest, {e: True})
    yield Answer(
        "FaultTree.top_event_probability",
        tree.top_event_probability(),
        top[None],
    )
    # Given that a member has failed, the others may have failed with it.
    occurred = {e: top[e] / has[e] for e in members}
    given = tree.conditional_probabilities()
    yield Answer(
        "FaultTree.conditional_probabilities given_occurred",
        [given.given_occurred[e] for e in members],
        [occurred[e] for e in members],
    )
    worth = tree.risk_achievement_worth()
    yield Answer(
        "FaultTree.risk_achievement_worth",
        [worth[e] for e in members],
        [occurred[e] / top[None] for e in members],
    )


# -- importance --------------------------------------------------------------


@drawn("every state counted")
def the_importance_of_each_event(rng):
    """Six events in seven gates, with probabilities from 1e-6 to 0.5: each
    measure of an event's importance, and of a pair's."""
    gates, events = random_tree(rng)
    q = some_chances(rng, events)
    p = the_rest(q)
    tree, counted = FaultTree(gates, q), Counted(gates, "top", events)
    top, none = counted.chance(q, p), counted.none(q, p)
    waits = {e: counted.pivotal(q, p, e) for e in events}
    occurred = {e: counted.given(q, p, {e: True}) for e in events}
    prevented = {e: counted.given(q, p, {e: False}) for e in events}

    def measure(name, right, **how):
        given = getattr(tree, name)(**how)
        return Answer(
            f"FaultTree.{name}",
            [given[e] for e in right],
            list(right.values()),
        )

    yield measure("birnbaum_importance", waits)
    caused = {e: waits[e] * q[e] / top for e in events}
    yield measure("criticality_importance", caused)
    yield measure(
        "criticality_importance",
        {e: waits[e] * p[e] / none for e in events},
        kind="success",
    )
    yield measure(
        "improvement_potential", {e: waits[e] * q[e] for e in events}
    )
    yield measure(
        "risk_achievement_worth", {e: occurred[e] / top for e in events}
    )
    # (Its inverse: 0 where the top event cannot occur without the event.)
    worth = tree.risk_reduction_worth()
    yield Answer(
        "FaultTree.risk_reduction_worth",
        [1 / worth[e] for e in events],
        [prevented[e] / top for e in events],
    )
    for by, sets in (("c", counted.cut_sets()), ("p", counted.path_sets())):
        holding = {e: [s for s in sets if e in s] for e in events}
        yield measure(
            "fussell_vesely",
            {e: counted.one_of(holding[e], q, p) / top for e in events},
            fv_type=by,
        )
    added = {
        e: sum(
            math.prod(q[i] for i in c) for c in counted.cut_sets() if e in c
        )
        for e in events
    }
    yield measure(
        "fussell_vesely",
        {e: added[e] / top for e in events},
        method="rare_event",
    )
    half = {e: np.float64(0.5) for e in events}
    yield measure(
        "structural_importance",
        {e: counted.pivotal(half, half, e) for e in events},
    )
    for change, by in (("uniform", waits), ("proportional", caused)):
        yield measure(
            "differential_importance",
            {e: by[e] / sum(by.values()) for e in events},
            change=change,
        )
    pairs = list(itertools.combinations(events, 2))
    corner = {
        pair: [
            counted.given(q, p, dict(zip(pair, held)))
            for held in ((1, 0), (0, 1), (1, 1), (0, 0))
        ]
        for pair in pairs
    }
    joint = tree.joint_importance()
    yield Answer(
        "FaultTree.joint_importance",
        [joint[pair] for pair in pairs],
        [a + b - c - d for a, b, c, d in corner.values()],
        size=[sum(corners) for corners in corner.values()],
    )
    given = tree.conditional_probabilities()
    yield Answer(
        "FaultTree.conditional_probabilities given_occurred",
        [given.given_occurred[e] for e in events],
        [occurred[e] for e in events],
    )
    yield Answer(
        "FaultTree.conditional_probabilities given_not_occurred",
        [given.given_not_occurred[e] for e in events],
        [prevented[e] for e in events],
    )
    yield Answer(
        "FaultTree.minimal_path_sets",
        differing(tree.minimal_path_sets(), counted.path_sets()),
        0,
    )


@drawn("every state counted")
def a_tree_with_not_gates(rng):
    """Six events, two of them under a NOT gate too: the top event's
    probability and every gate's, what each event changes, either way, and
    the sets of events, occurred and not, that bring it about."""
    gates, events = random_tree(rng)
    for i, gate in enumerate(["left", "right"]):
        # One of a gate's events the other way round.
        kind, *votes, inputs = gates[f"g{2 * i}"]
        turned = str(rng.choice(inputs))
        gates[f"not {turned} {i}"] = ("not", [turned])
        inputs = [f"not {turned} {i}" if e == turned else e for e in inputs]
        gates[f"g{2 * i}"] = (kind, *votes, inputs)
    q = some_chances(rng, events)
    p = the_rest(q)
    tree = FaultTree(gates, q)
    counted = {gate: Counted(gates, gate, events) for gate in gates}
    yield Answer(
        "FaultTree.top_event_probability",
        tree.top_event_probability(),
        counted["top"].chance(q, p),
    )
    given = tree.gate_probabilities()
    yield Answer(
        "FaultTree.gate_probabilities",
        [given[gate] for gate in gates],
        [counted[gate].chance(q, p) for gate in gates],
    )
    occurred, prevented = (
        np.array([counted["top"].given(q, p, {e: held}) for e in events])
        for held in (True, False)
    )
    waits = tree.birnbaum_importance()
    yield Answer(
        "FaultTree.birnbaum_importance",
        [waits[e] for e in events],
        occurred - prevented,
        size=occurred + prevented,
    )
    # Every pair of sets of events, one occurred and the other not, that
    # settles the top event, and would not with an event let go.
    brings = counted["top"].brings
    settles = {
        (yes, no)
        for taken in itertools.product((0, 1, 2), repeat=len(events))
        for yes, no in [
            tuple(
                frozenset(e for e, x in zip(events, taken) if x == which)
                for which in (1, 2)
            )
        ]
        if all(
            s in brings
            for s in counted["top"].states
            if yes <= s and not no & s
        )
    }
    prime = [
        (yes, no)
        for yes, no in settles
        if not any((yes - {e}, no - {e}) in settles for e in yes | no)
    ]
    yield Answer(
        "FaultTree.prime_implicants",
        differing(
            [(i.occurred, i.not_occurred) for i in tree.prime_implicants()],
            prime,
        ),
        0,
    )


# -- lives -------------------------------------------------------------------


class Law:
    """A life from the range as surpyval gives it (``model``), and its
    probabilities written out: of a failure by ``t`` (``ff``), of none
    (``sf``), and its density (``df``)."""

    def __init__(self, rng, mean, whole=False):
        spread = math.exp(rng.uniform(math.log(0.1), math.log(3)))
        kind = str(rng.choice(["weibull", "lognormal", "gamma"]))
        #: The shares dead on arrival, and that never fail.
        dead = never = 0.0
        if not whole and rng.random() < 0.5:
            dead, never = rng.uniform(0, 0.5, 2)
        if kind == "weibull":
            shape = brentq(
                lambda k: gamma(1 + 2 / k) / gamma(1 + 1 / k) ** 2
                - 1
                - spread**2,
                0.3,
                20,
            )
            self.given = [mean / gamma(1 + 1 / shape), shape]
        elif kind == "lognormal":
            sigma = math.sqrt(math.log1p(spread**2))
            self.given = [math.log(mean) - sigma**2 / 2, sigma]
        else:
            self.given = [1 / spread**2, 1 / spread**2 / mean]
        maker = {
            "weibull": surv.Weibull,
            "lognormal": surv.LogNormal,
            "gamma": surv.Gamma,
        }[kind]
        shares = {"f0": dead, "lfp_p": 1 - never} if dead or never else {}
        self.model = maker.from_params(self.given, **shares)
        self.kind, self.mean = kind, mean
        self.dead, self.fails = dead, 1 - never - dead

    def parts(self, t):
        """The life's own: its probabilities of a failure by ``t`` and of
        none, and its density."""
        a, b = self.given
        t = np.asarray(t, dtype=float)
        if self.kind == "weibull":
            hazard = (t / a) ** b
            none = np.exp(-hazard)
            return -np.expm1(-hazard), none, b / t * hazard * none
        if self.kind == "lognormal":
            z = (np.log(t) - a) / b
            density = np.exp(-(z**2) / 2) / (t * b * math.sqrt(2 * math.pi))
            return ndtr(z), ndtr(-z), density
        log = a * math.log(b) + (a - 1) * np.log(t) - b * t - gammaln(a)
        return gammainc(a, b * t), gammaincc(a, b * t), np.exp(log)

    def ff(self, t):
        return self.dead + self.fails * self.parts(t)[0]

    def sf(self, t):
        never = 1 - self.dead - self.fails
        return never + self.fails * self.parts(t)[1]

    def df(self, t):
        return self.fails * self.parts(t)[2]


def some_lives(rng, events, whole=False) -> dict:
    """A life for each of ``events``, of a mean from 100 to 10,000 h; with
    ``whole``, all of which end, and none of them at 0."""
    return {e: Law(rng, 10 ** rng.uniform(2, 4), whole) for e in events}


#: A Gauss rule for the integrals over time.
POINTS, WEIGHTS = np.polynomial.legendre.leggauss(8)


def over_time(f, longest):
    """The integral of ``f`` over all time, by the rule on each of 1,200
    pieces of the logarithm of the time (``longest`` the longest mean)."""
    edges = np.linspace(
        math.log(longest * 1e-14), math.log(longest * 1e6), 1201
    )
    half = np.diff(edges)[:, None] / 2
    t = np.exp(edges[:-1, None] + half * (POINTS + 1))
    return np.sum(half * WEIGHTS * t * f(t), axis=(-2, -1))


@drawn("every state counted at each time, the lives' laws written out")
def a_tree_of_lives(rng):
    """Six events in seven gates, each with a life of its own, some dead on
    arrival and some that never end: the top event's probability by each
    time, its density and its hazard, and what each event has to do with
    it, from a thousandth of the longest mean life to a hundred of them."""
    gates, events = random_tree(rng)
    law = some_lives(rng, events)
    tree = FaultTree(gates, {e: law[e].model for e in events})
    counted = Counted(gates, "top", events)
    longest = max(x.mean for x in law.values())
    t = longest * 10 ** rng.uniform(-3, 2, 5)
    q = {e: law[e].ff(t) for e in events}
    p = {e: law[e].sf(t) for e in events}
    top, none = counted.chance(q, p), counted.none(q, p)
    waits = {e: counted.pivotal(q, p, e) for e in events}
    density = sum(waits[e] * law[e].df(t) for e in events)
    yield Answer("FaultTree.ff", tree.ff(t), top)
    yield Answer("FaultTree.sf", tree.sf(t), none)
    hazard = [
        -math.log1p(-f) if f < 0.5 else -math.log(r) for f, r in zip(top, none)
    ]
    yield Answer("FaultTree.Hf", tree.Hf(t), hazard)
    # A density by the hour is as small as the lives are long.
    yield Answer("FaultTree.df", longest * tree.df(t), longest * density)
    yield Answer(
        "FaultTree.hf",
        (longest * tree.hf(t))[none > 1e-9],
        (longest * density / none)[none > 1e-9],
    )
    given = tree.birnbaum_importance(t)
    yield Answer(
        "FaultTree.birnbaum_importance",
        [given[e] for e in events],
        [waits[e] for e in events],
    )
    gate = tree.gate_probabilities(t)
    yield Answer(
        "FaultTree.gate_probabilities",
        [gate[g] for g in gates],
        [Counted(gates, g, events).chance(q, p) for g in gates],
    )


@drawn("every state counted at each time, and integrated over time")
def how_long_a_tree_lasts(rng):
    """Six events in seven gates, each with a life that ends: the mean time
    to the top event, the time by which it has occurred with some
    probability, and which event brings it about."""
    gates, events = random_tree(rng)
    law = some_lives(rng, events, whole=True)
    tree = FaultTree(gates, {e: law[e].model for e in events})
    counted = Counted(gates, "top", events)
    longest = max(x.mean for x in law.values())

    def chances(t):
        return (
            {e: law[e].ff(t) for e in events},
            {e: law[e].sf(t) for e in events},
        )

    yield Answer(
        "FaultTree.mean",
        tree.mean(),
        over_time(lambda t: counted.none(*chances(t)), longest),
    )

    def when(fraction):
        """The time by which it has occurred with probability ``fraction``."""
        log = brentq(
            lambda u: counted.chance(*chances(np.exp(u))) - fraction,
            math.log(longest * 1e-14),
            math.log(longest * 1e6),
            xtol=1e-12,
        )
        return math.exp(log)

    x = rng.uniform(0.1, 60)
    yield Answer("FaultTree.bx_life", tree.bx_life(x), when(x / 100))
    yield Answer(
        "FaultTree.time_to_reliability",
        tree.time_to_reliability(1 - x / 100),
        when(x / 100),
    )
    cause = [
        over_time(
            lambda t: counted.pivotal(*chances(t), e) * law[e].df(t), longest
        )
        for e in events
    ]
    given = tree.barlow_proschan_importance()
    yield Answer(
        "FaultTree.barlow_proschan_importance",
        [given[e] for e in events],
        [x / sum(cause) for x in cause],
    )


@drawn("closed form: each life's slope in its parameters, every state counted")
def what_a_parameter_changes(rng):
    """Six events in seven gates, of exponential and Weibull lives: the top
    event's probability's slope in each parameter, and what it is with each
    a tenth less or more."""
    gates, events = random_tree(rng)
    counted = Counted(gates, "top", events)
    given = {
        e: (
            [10 ** rng.uniform(-4, -2)]
            if rng.random() < 0.5
            else [10 ** rng.uniform(2, 4), rng.uniform(0.5, 5)]
        )
        for e in events
    }
    models = {
        e: (surv.Exponential if len(x) == 1 else surv.Weibull).from_params(x)
        for e, x in given.items()
    }
    names = {1: ["failure_rate"], 2: ["alpha", "beta"]}
    tree = FaultTree(gates, models)
    t = 10 ** rng.uniform(1.5, 3.5)

    def chances(given):
        hazard = {
            e: x[0] * t if len(x) == 1 else (t / x[0]) ** x[1]
            for e, x in given.items()
        }
        return (
            {e: np.float64(-math.expm1(-h)) for e, h in hazard.items()},
            {e: np.float64(math.exp(-h)) for e, h in hazard.items()},
            hazard,
        )

    q, p, hazard = chances(given)
    slope = {}
    for e, x in given.items():
        waits = counted.pivotal(q, p, e) * p[e]
        if len(x) == 1:
            slope[e, "failure_rate"] = waits * t
        else:
            slope[e, "alpha"] = -waits * hazard[e] * x[1] / x[0]
            slope[e, "beta"] = waits * hazard[e] * math.log(t / x[0])
    of = {
        (e, name): x[i]
        for e, x in given.items()
        for i, name in enumerate(names[len(x)])
    }
    sensitivity = tree.parameter_sensitivity(t)
    # (Of the probability that it has not occurred, and each as what a
    # change of the parameter's own size would do.)
    yield Answer(
        "FaultTree.parameter_sensitivity",
        [sensitivity[e][name] * of[e, name] for e, name in slope],
        [-slope[key] * of[key] for key in slope],
    )
    rows = {(row.key, row.name): row for row in tree.tornado(t).rows}
    for end, by in (("value_low", 0.9), ("value_high", 1.1)):
        right = []
        for e, name in slope:
            moved = {k: list(x) for k, x in given.items()}
            moved[e][names[len(moved[e])].index(name)] *= by
            right.append(counted.chance(*chances(moved)[:2]))
        yield Answer(
            f"FaultTree.tornado {end}",
            [getattr(rows[key], end) for key in slope],
            right,
        )


# -- repaired events ---------------------------------------------------------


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
        yield Answer(
            f"FaultTree.{at_times}", getattr(tree, at_times)(hours), printed
        )
        yield Answer(
            f"FaultTree.{settled} in the long run",
            getattr(tree, settled)(),
            printed[-1],
        )


class Part:
    """A part drawn from the range, new at 0: what the package is given of
    it (``spec``), and the states it goes through.

    Its life, and its repair, is exponential, or stages in turn (it wears
    out), or one of two exponentials by chance (early failures and a long
    tail). Some units are dead on arrival. Or its failures are found by a
    test, each ``interval`` steps, and repaired at once."""

    def __init__(self, rng, plain=False, interval=None):
        self.mean = 10 ** rng.uniform(2, 4)
        self.interval = interval
        self.life, life = self._stages(rng, self.mean, plain)
        self.dead = 0.0
        if not plain and interval is None and len(self.life) == 1:
            self.dead = rng.uniform(0, 0.5)
            life = functools.partial(life, f0=self.dead)
        mean = self.mean * 10 ** rng.uniform(-5, 0)
        self.repair, repair = self._stages(rng, mean, plain)
        self.spec = {"reliability": life(), "repairability": repair()}

    @staticmethod
    def _stages(rng, mean, plain):
        """A time as routes, each with its chance and the rates of its
        stages in turn, and what makes surpyval's model of it."""
        kind = "exponential"
        if not plain:
            kind = str(rng.choice(["exponential", "stages", "mixture"]))
        if kind == "stages":
            k = int(rng.integers(2, 5))
            model = functools.partial(surv.Gamma.from_params, [k, k / mean])
            return [(1.0, [k / mean] * k)], model
        if kind == "mixture":
            share, by = rng.uniform(0.05, 0.6), 10 ** rng.uniform(0.3, 1.5)
            rates = [by / mean, (1 - share) / (1 - share / by) / mean]
            model = functools.partial(
                surv.MixtureModel.from_params,
                surv.Exponential,
                [[r] for r in rates],
                [share, 1 - share],
            )
            return [(share, rates[:1]), (1 - share, rates[1:])], model
        rate = 1 / mean
        model = functools.partial(surv.Exponential.from_params, [rate])
        return [(1.0, [rate])], model

    def tested(self, step):
        """The same with its test each ``interval`` steps."""
        self.spec["repairability"] = "instant"
        self.spec["inspection"] = {"interval": self.interval * step}
        return self

    def fails(self):
        """The states a failure may leave it in, with their chances."""
        if self.interval is not None:
            return [(1.0, ("down", None, 0))]
        return [
            (share, ("down", i, 0)) for i, (share, _) in enumerate(self.repair)
        ]

    def starts(self):
        """What a unit put in may do: the state after, its chance, and
        whether it is dead on arrival."""
        for i, (share, _) in enumerate(self.life):
            yield (1 - self.dead) * share, ("up", i, 0), False
        for share, state in self.fails():
            yield self.dead * share, state, True

    def moves(self, state):
        """The changes from ``state``: the rate, the state after, and
        whether a unit put in then is dead on arrival."""
        kind, route, stage = state
        if route is None:
            return  # found by its test alone
        rates = (self.life if kind == "up" else self.repair)[route][1]
        if stage + 1 < len(rates):
            yield rates[stage], (kind, route, stage + 1), False
        elif kind == "up":
            for share, after in self.fails():
                yield rates[stage] * share, after, False
        else:
            for share, after, dead in self.starts():
                yield rates[stage] * share, after, dead


class Repaired:
    """The parts of a system followed together, down whenever the set of
    parts that are is one that ``fails``. ``shared`` lists causes that fail
    several parts at once: a rate, and their names."""

    def __init__(self, parts, fails, shared=()):
        self.parts, self.fails, self.shared = parts, fails, shared
        self.names = list(parts)
        begins = [
            [(share, state) for share, state, _ in parts[n].starts()]
            for n in self.names
        ]
        start = {}
        for joint in itertools.product(*begins):
            chance = math.prod(share for share, _ in joint)
            if chance > 0:
                state = tuple(state for _, state in joint)
                start[state] = start.get(state, 0.0) + chance
        #: The chance that it is down at 0, a failure at an exact time.
        self.at_first = sum(x for s, x in start.items() if self.is_down(s))
        self.tested = [n for n in self.names if parts[n].interval]
        self.chain = Chain(
            start,
            self.moves,
            lambda state: {"down": 1.0} if self.is_down(state) else {},
            {n: functools.partial(self.test, n) for n in self.tested},
        )

    def down(self, state) -> frozenset:
        return frozenset(
            n for n, own in zip(self.names, state) if own[0] == "down"
        )

    def is_down(self, state) -> bool:
        return self.fails(self.down(state))

    def with_one(self, state, i, own) -> tuple:
        return (*state[:i], own, *state[i + 1 :])

    def moves(self, state):
        down = self.down(state)
        for i, name in enumerate(self.names):
            for rate, after, dead in self.parts[name].moves(state[i]):
                # (A unit dead on arrival works for the instant it is put
                # in.)
                before = down - {name} if dead else down
                yield rate, *self.counted(before, state, {i: after})
        for rate, names in self.shared:
            hit = {
                self.names.index(n): self.parts[n].fails()[0][1]
                for n in names
                if n not in down
            }
            if hit:
                yield rate, *self.counted(down, state, hit)

    def counted(self, before, state, changed):
        """The state after, and whether the system has just failed."""
        for i, own in changed.items():
            state = self.with_one(state, i, own)
        failed = not self.fails(before) and self.is_down(state)
        return state, {"failures": 1.0} if failed else {}

    def test(self, name, state):
        """What a test of ``name`` does: new again if it was down."""
        i = self.names.index(name)
        if state[i][0] == "up":
            return [(1.0, state, {})]
        return [
            (share, self.with_one(state, i, own), {})
            for share, own, _ in self.parts[name].starts()
        ]

    def rate(self, state) -> float:
        """How often it fails from ``state``."""
        return sum(
            rate * counts.get("failures", 0.0)
            for rate, _, counts in self.moves(state)
        )

    def schedule(self, end) -> list:
        """The tests up to ``end``, in steps."""
        return [
            (k * self.parts[n].interval, n)
            for n in self.tested
            for k in range(1, int(end // self.parts[n].interval) + 1)
        ]

    def follow(self, steps, step):
        return self.chain.follow(steps, step, self.schedule(max(steps)))

    def long_run(self, step) -> dict:
        if not self.tested:
            return self.chain.long_run()
        period = math.lcm(*(self.parts[n].interval for n in self.tested))
        return self.chain.long_run(step, period, self.schedule(period))


def some_parts(rng, names):
    """Parts of the kinds in the range by name, all but two of them
    exponential, one or two of them tested; the step their times are whole
    numbers of; and some times, in steps, from a hundred-thousandth of the
    longest mean life to a hundred of them (or to a hundred tests)."""
    drawn_at = rng.permutation(names)
    parts = {n: Part(rng, plain=n not in drawn_at[:2]) for n in names}
    step = max(x.mean for x in parts.values()) * 1e-6
    longest = 1e8
    if rng.random() < 0.6:
        first = int(1e6 * 10 ** rng.uniform(-2, 1))
        longest = min(longest, 100 * first)
        for i, name in enumerate(drawn_at[-int(rng.integers(1, 3)) :]):
            every = first * int(rng.integers(1, 3) if i else 1)
            parts[name] = Part(rng, True, every).tested(step)
    steps = np.unique((longest * 10 ** rng.uniform(-6, 0, 4)).astype(int) + 1)
    return parts, step, steps


def how_it_fails(name, system, repaired, step, steps):
    """What every class gives of a system of repaired parts, at the times
    and in the long run, against its chain."""
    t = steps * step
    followed = repaired.follow(steps, step)
    down = followed.probability(repaired.is_down)
    up = followed.probability(lambda s: not repaired.is_down(s))
    often = followed.probability(repaired.rate)
    mean = {"FaultTree": "mean_unavailability"}
    yield Answer(
        f"{name}.point_unavailability", system.point_unavailability(t), down
    )
    yield Answer(
        f"{name}.{mean.get(name, 'mission_unavailability')}",
        getattr(system, mean.get(name, "mission_unavailability"))(t),
        followed.count("down") / t,
    )
    # A rate by the hour is as small as the lives are long.
    longest = max(x.mean for x in repaired.parts.values())
    yield Answer(
        f"{name}.failure_frequency",
        longest * system.failure_frequency(t),
        longest * often,
    )
    yield Answer(
        f"{name}.vesely_rate",
        longest * system.vesely_rate(t),
        longest * often / up,
    )
    yield Answer(
        f"{name}.expected_failures",
        system.expected_failures(t),
        repaired.at_first + followed.count("failures"),
    )
    settled = repaired.long_run(step)
    states = repaired.chain.states
    share = {
        held: sum(settled[s] for s in states if repaired.is_down(s) == held)
        for held in (True, False)
    }
    often = settled.get("failures", 0.0)
    yield Answer(
        f"{name}.mean_unavailability in the long run",
        system.mean_unavailability(),
        share[True],
    )
    yield Answer(
        f"{name}.system_failure_frequency",
        longest * system.system_failure_frequency(),
        longest * often,
    )
    yield Answer(
        f"{name}.vesely_rate in the long run",
        longest * system.vesely_rate(),
        longest * often / share[False],
    )


@drawn("every state of the parts followed (chain)")
def a_bridge_of_repaired_parts(rng):
    """Five parts in a bridge, repaired or tested, drawn as a diagram, a
    network and a fault tree: how often each fails, at times and in the
    long run, and of the time it is up."""
    parts, step, steps = some_parts(rng, list("abcde"))
    cuts = ["ab", "de", "ace", "bcd"]
    repaired = Repaired(
        parts, lambda down: any(down.issuperset(c) for c in cuts)
    )
    specs = {n: part.spec for n, part in parts.items()}
    ends = {"a": "sx", "b": "sy", "c": "xy", "d": "xt", "e": "yt"}
    edges = ["sa", "sb", "ac", "bc", "ad", "cd", "be", "ce", "dt", "et"]
    gates = {f"cut {c}": ("and", list(c)) for c in cuts}
    for name, system in (
        ("RepairableRBD", RepairableRBD([tuple(x) for x in edges], specs)),
        (
            "Network",
            Network({n: (*ends[n], specs[n]) for n in specs}, "s", "t"),
        ),
        (
            "FaultTree",
            FaultTree({"top": ("or", list(gates)), **gates}, specs),
        ),
    ):
        yield from how_it_fails(name, system, repaired, step, steps)


@drawn("every state of the events followed (chain), and counted at each time")
def a_tree_of_repaired_events(rng):
    """Five events in seven gates, repaired or tested: how often the top
    event occurs, and at each time every gate's probability, each event's
    importance and the cut sets."""
    gates, events = random_tree(rng, 5)
    parts, step, steps = some_parts(rng, events)
    counted = {gate: Counted(gates, gate, events) for gate in gates}
    repaired = Repaired(parts, lambda down: down in counted["top"].brings)
    tree = FaultTree(gates, {e: parts[e].spec for e in events})
    yield from how_it_fails("FaultTree", tree, repaired, step, steps)
    t = steps * step
    followed = repaired.follow(steps, step)
    q, p = (
        {
            e: followed.probability(lambda s: (e in repaired.down(s)) == held)
            for e in events
        }
        for held in (True, False)
    )
    top = counted["top"].chance(q, p)
    given = tree.gate_probabilities(t)
    yield Answer(
        "FaultTree.gate_probabilities",
        [given[gate] for gate in gates],
        [counted[gate].chance(q, p) for gate in gates],
    )
    waits = {e: counted["top"].pivotal(q, p, e) for e in events}
    for name, right in (
        ("birnbaum_importance", waits),
        ("criticality_importance", {e: waits[e] * q[e] / top for e in events}),
    ):
        given = getattr(tree, name)(t)
        yield Answer(
            f"FaultTree.{name}",
            [given[e] for e in events],
            [right[e] for e in events],
        )
    ranked = {c.events: c for c in tree.ranked_cut_sets(t[-1])}
    sets = counted["top"].cut_sets()
    chance = [math.prod(q[e][-1] for e in c) for c in sets]
    yield Answer(
        "FaultTree.ranked_cut_sets probability",
        [ranked[c].probability for c in sets],
        chance,
    )
    yield Answer(
        "FaultTree.ranked_cut_sets share",
        [ranked[c].share for c in sets],
        np.array(chance) / top[-1],
    )


@drawn("every state of the events followed (chain)")
def a_repaired_tree_with_a_shared_cause(rng):
    """Five events in seven gates, each of a constant failure rate and
    repair rate, two or three of them alike, which a share of their
    failures fails together."""
    gates, events = random_tree(rng, 5)
    parts = {e: Part(rng, plain=True) for e in events}
    size = int(rng.integers(2, 4))
    members = [events[i] for i in rng.choice(5, size=size, replace=False)]
    beta = rng.uniform(0.01, 0.5)
    alike = parts[members[0]]
    spec, rate = alike.spec, alike.life[0][1][0]
    # In the chain, each member's own failures come at what is left.
    alike.life = [(1.0, [(1 - beta) * rate])]
    parts |= dict.fromkeys(members, alike)
    counted = Counted(gates, "top", events)
    repaired = Repaired(
        parts, lambda down: down in counted.brings, [(beta * rate, members)]
    )
    tree = FaultTree(
        gates,
        {e: spec if e in members else parts[e].spec for e in events},
        ccf_groups=[CCFGroup(members, BetaFactor(beta))],
    )
    step = max(x.mean for x in parts.values()) * 1e-6
    steps = np.unique((1e8 * 10 ** rng.uniform(-6, 0, 4)).astype(int) + 1)
    yield from how_it_fails("FaultTree", tree, repaired, step, steps)


# -- dynamic gates -----------------------------------------------------------


class InTurn:
    """The events of some dynamic gates followed together, each at a stage
    of its life or occurred (None), by the gates' words: which events age,
    and how fast, and whether those of a PAND have occurred in its
    order."""

    def __init__(self, gates, parts):
        self.gates, self.parts = gates, parts
        self.names = list(parts)
        begins = [
            [
                (share, None if dead else state[1:])
                for share, state, dead in part.starts()
            ]
            for part in parts.values()
        ]
        start = {}
        for joint in itertools.product(*begins):
            state = self.in_order(tuple(own for _, own in joint))
            chance = math.prod(share for share, _ in joint)
            start[state] = start.get(state, 0.0) + chance
        self.chain = Chain(start, self.moves)

    def happened(self, own, inputs) -> list:
        return [own[self.names.index(n)] is None for n in inputs]

    def in_order(self, own, lost=frozenset()):
        """The state: the events' own, and the PAND gates lost, those whose
        events so far are not its first ones."""
        for gate, (kind, *_, inputs) in self.gates.items():
            happened = self.happened(own, inputs)
            if kind == "pand" and happened != sorted(happened, reverse=True):
                lost = lost | {gate}
        return own, lost

    def pace(self, name, own) -> float:
        """How fast ``name`` ages: behind the first of a SPARE's events
        still to occur at the gate's dormancy, of a SEQ's not at all."""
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
            route, stage = own[i]
            rates = self.parts[name].life[route][1]
            after = None if stage + 1 == len(rates) else (route, stage + 1)
            turned = (*own[:i], after, *own[i + 1 :])
            pace = self.pace(name, own)
            yield pace * rates[stage], self.in_order(turned, lost), {}

    def occurred(self, gate, state) -> bool:
        own, lost = state
        return gate not in lost and all(
            self.happened(own, self.gates[gate][-1])
        )


def some_dormancy(rng) -> float:
    """Cold, hot or between them."""
    return float(rng.choice([0.0, 1.0, rng.uniform()]))


@drawn("every stage of the events' lives followed (chain), then counted")
def a_tree_with_dynamic_gates(rng):
    """Two gates drawn from PAND, SPARE (cold, warm or hot) and SEQ, each
    of two or three events, and two events that a third brings about when
    it occurs (FDEP), under two gates and the top: the probability by each
    time of the top event, that it has not occurred, and of every gate."""
    parts, dynamic = {}, {}
    for gate in ("first", "second"):
        kind = str(rng.choice(["pand", "spare", "seq"]))
        inputs = [f"{gate} {i}" for i in range(int(rng.integers(2, 4)))]
        more = [some_dormancy(rng)] if kind == "spare" else []
        dynamic[gate] = (kind, *more, inputs)
        parts |= {n: Part(rng) for n in inputs}
    static = {
        "left": (str(rng.choice(["or", "and"])), ["first", "x"]),
        "right": (str(rng.choice(["or", "and"])), ["second", "y"]),
        "top": (str(rng.choice(["or", "and"])), ["left", "right"]),
    }
    parts |= {n: Part(rng) for n in ("x", "y", "supply")}
    tree = FaultTree(
        {**static, **dynamic, "power": ("fdep", "supply", ["x", "y"])},
        {n: part.spec["reliability"] for n, part in parts.items()},
    )
    step = max(x.mean for x in parts.values()) * 1e-6
    steps = np.unique((1e8 * 10 ** rng.uniform(-6, 0, 4)).astype(int) + 1)
    q, p = {}, {}
    alone = {n: ("pand", [n]) for n in ("x", "y", "supply")}
    for gate, (kind, *more, inputs) in {**dynamic, **alone}.items():
        chain = InTurn(
            {gate: (kind, *more, inputs)}, {n: parts[n] for n in inputs}
        )
        followed = chain.chain.follow(steps, step)
        name = f"{gate} itself" if gate in "xy" else gate
        q[name] = followed.probability(lambda s: chain.occurred(gate, s))
        p[name] = followed.probability(lambda s: not chain.occurred(gate, s))
    written = {n: ("or", [f"{n} itself", "supply"]) for n in "xy"} | static
    counted = {gate: Counted(written, gate, q) for gate in static}
    t = steps * step
    yield Answer("FaultTree.ff", tree.ff(t), counted["top"].chance(q, p))
    yield Answer("FaultTree.sf", tree.sf(t), counted["top"].none(q, p))
    given = tree.gate_probabilities(t)
    yield Answer(
        "FaultTree.gate_probabilities",
        [given[gate] for gate in [*dynamic, *static]],
        [q[gate] for gate in dynamic]
        + [counted[gate].chance(q, p) for gate in static],
    )


@drawn("every stage of the events' lives followed (chain)")
def a_tree_whose_dynamic_gates_share_an_event(rng):
    """A guard that fails before the duty pump, or the duty pump and its
    standby failing, bring the top event about. The gates share the pump,
    so it is simulated: the probability by three times, and the times to
    the top event drawn."""
    parts = {n: Part(rng) for n in ("guard", "duty", "standby")}
    gates = {
        "hazard": ("pand", ["guard", "duty"]),
        "no flow": ("spare", some_dormancy(rng), ["duty", "standby"]),
    }
    tree = FaultTree(
        {"loss": ("or", list(gates)), **gates},
        {n: part.spec["reliability"] for n, part in parts.items()},
    )
    step = parts["duty"].mean * 1e-3
    steps = np.array([300, 1000, 3000])
    chain = InTurn(gates, parts)
    right = chain.chain.follow(steps, step).probability(
        lambda s: any(chain.occurred(gate, s) for gate in gates)
    )
    n = 20_000
    error = np.sqrt(right * (1 - right) / n)
    seed = int(rng.integers(2**32))
    t = steps * step
    yield Answer(
        "FaultTree.ff",
        tree.ff(t, method="simulate", mc_samples=n, seed=seed),
        right,
        standard_error=error,
    )
    times = tree.random(n, seed=seed)
    yield Answer(
        "FaultTree.random",
        np.mean(times[:, None] <= t, axis=0),
        right,
        standard_error=error,
    )


# -- error factors -----------------------------------------------------------


@problem(NASA + "Table 7-1, page 86")
def a_rate_of_a_data_table():
    """A failure rate of 2.55E-05 (the mean), median 6.58E-06, with an
    error factor of 15."""
    yield Answer(
        "error_factor mean", error_factor(15, median=6.58e-6).mean(), 2.55e-5
    )
    yield Answer(
        "error_factor median",
        error_factor(15, mean=2.55e-5).qf(0.5),
        6.58e-6,
    )


@drawn("closed form: a lognormal's mean and percentiles, in 40 digits")
def an_error_factor(rng):
    """An error factor from 1.1 to 100 at a level from 0.8 to 0.99, about
    a mean from 1e-9 to 1."""
    ef = math.exp(rng.uniform(math.log(1.1), math.log(100)))
    mean = 10 ** rng.uniform(-9, 0)
    level = rng.uniform(0.8, 0.99)
    with mpmath.workdps(40):
        z = mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(level) - 1)
        sigma = mpmath.log(ef) / z
        median = mpmath.mpf(mean) * mpmath.exp(-(sigma**2) / 2)
        at = [median / ef, median, median * ef]
    given = error_factor(ef, mean=mean, level=level)
    yield Answer(
        "error_factor percentiles",
        given.qf([1 - level, 0.5, level]),
        [float(x) for x in at],
    )
    given = error_factor(ef, median=float(median), level=level)
    yield Answer("error_factor mean", given.mean(), mean)


@problem(
    "published: J. Choi, An Analytical SOKC Solver for Log-normal "
    "Distribution, Transactions of the Korean Nuclear Society Spring "
    "Meeting, Jeju, May 2018, equations 1 and 3 (two identical valves)"
)
def two_alike_valves():
    """Two valves of one failure probability X, lognormal about 1e-3 with
    an error factor of 3, must both fail: X^2 is lognormal, of twice the
    mu and the sigma."""
    n = 2**14
    tree = FaultTree(
        {"top": ("and", ["one", "two"])},
        {"one": 1e-3, "two": 1e-3},
        uncertainty={("one", "two"): {"p": error_factor(3, mean=1e-3)}},
    )
    band = tree.top_event_probability_uncertainty(n_draws=n, seed=1)
    sigma = 2 * math.log(3) / ndtri(0.95)
    median = 1e-6 * math.exp(-(sigma**2) / 4)
    name = "FaultTree.top_event_probability_uncertainty"
    yield Answer(f"{name} nominal", band.nominal, 1e-6)
    yield Answer(
        f"{name} mean",
        band.mean,
        median * math.exp(sigma**2 / 2),
        standard_error=band.mean_se,
    )
    for q in (0.05, 0.5, 0.95):
        z = ndtri(q)
        right = median * math.exp(sigma * z)
        density = math.exp(-z * z / 2) / math.sqrt(2 * math.pi) / sigma
        yield Answer(
            f"{name} percentile",
            band.percentile(100 * q),
            right,
            standard_error=right * math.sqrt(q * (1 - q) / n) / density,
        )


@problem(
    "closed form: a lognormal's percentiles and mean, and the mean of "
    "exp(-X) by quadrature in 30 digits"
)
def a_rate_with_an_error_factor():
    """Three parts of one failure rate, lognormal of median 1e-4 an hour
    with an error factor of 3, any of which brings the top event about: it
    comes at three times that rate, which every result follows."""
    n, median, sigma = 2**14, 1e-4, math.log(3) / ndtri(0.95)
    rate = {"failure_rate": error_factor(3, median=median)}
    life = surv.Exponential.from_params([median])
    tree = FaultTree(
        {"top": ("or", ["a", "b", "c"])},
        dict.fromkeys("abc", life),
        uncertainty={("a", "b", "c"): rate},
    )

    def band(name, result, right, slope, mean):
        """``right`` at a rate, and its slope in the rate's logarithm."""
        yield Answer(f"{name} nominal", result.nominal, right(median))
        yield Answer(
            f"{name} mean", result.mean, mean, standard_error=result.mean_se
        )
        for q in (0.05, 0.5, 0.95):
            z = ndtri(q)
            at = median * math.exp(math.copysign(sigma, slope(median)) * z)
            density = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            yield Answer(
                f"{name} percentile",
                result.percentile(100 * q),
                right(at),
                standard_error=abs(slope(at))
                * sigma
                * math.sqrt(q * (1 - q) / n)
                / density,
            )

    how = {"n_draws": n, "seed": 1}
    hours = 5000.0
    with mpmath.workdps(30):
        survives = mpmath.quad(
            lambda z: mpmath.npdf(z)
            * mpmath.exp(-3 * hours * median * mpmath.exp(sigma * z)),
            range(-12, 13),
        )
    yield from band(
        "FaultTree.sf_uncertainty",
        tree.sf_uncertainty(hours, **how),
        lambda r: math.exp(-3 * r * hours),
        lambda r: -3 * r * hours * math.exp(-3 * r * hours),
        float(survives),
    )
    # The rest are a number over the rate.
    for name, result, over in (
        ("mean_uncertainty", tree.mean_uncertainty(**how), 1),
        (
            "bx_life_uncertainty",
            tree.bx_life_uncertainty(10, **how),
            -math.log(0.9),
        ),
        (
            "time_to_reliability_uncertainty",
            tree.time_to_reliability_uncertainty(0.5, **how),
            math.log(2),
        ),
    ):
        yield from band(
            f"FaultTree.{name}",
            result,
            lambda r: over / (3 * r),
            lambda r: -over / (3 * r),
            over / (3 * median) * math.exp(sigma**2 / 2),
        )


@drawn("every state counted, with the moments of the lognormals")
def events_with_error_factors(rng):
    """A tree of repeated events, two of them on one probability and two
    on another, each with an error factor: the mean over them."""
    gates, events = random_tree(rng)
    tuples = [tuple(events[:2]), tuple(events[2:4])]
    tuples += [(e,) for e in events[4:]]
    law, given, known = {}, {}, {}
    for members in tuples:
        ef = math.exp(rng.uniform(math.log(1.2), math.log(3)))
        sigma = math.log(ef) / ndtri(0.95)
        median = math.exp(-7 * sigma) * 10 ** rng.uniform(-2, 0)
        law[members] = median, sigma
        given |= {e: median * math.exp(sigma**2 / 2) for e in members}
        known[members] = {"p": error_factor(ef, median=median)}
    counted = Counted(gates, "top", events)

    def together(members, k):
        """The mean of X^k (1 - X)^(n - k)."""
        median, sigma = law[members]
        return mpmath.fsum(
            (-1) ** j
            * math.comb(len(members) - k, j)
            * mpmath.mpf(median) ** (k + j)
            * mpmath.exp((k + j) ** 2 * mpmath.mpf(sigma) ** 2 / 2)
            for j in range(len(members) - k + 1)
        )

    with mpmath.workdps(40):
        right = mpmath.fsum(
            mpmath.fprod(
                together(members, len(state & set(members)))
                for members in tuples
            )
            for state in counted.brings
        )
    q = {e: np.float64(x) for e, x in given.items()}
    p = {e: 1 - x for e, x in q.items()}
    tree = FaultTree(gates, given, uncertainty=known)
    band = tree.top_event_probability_uncertainty(
        n_draws=2**12, seed=int(rng.integers(2**32))
    )
    name = "FaultTree.top_event_probability_uncertainty"
    yield Answer(f"{name} nominal", band.nominal, counted.chance(q, p))
    yield Answer(
        f"{name} mean", band.mean, float(right), standard_error=band.mean_se
    )
