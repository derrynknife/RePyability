"""Fault trees: every state of the events counted, by what the gates' words
say, and trees with published numbers.

A tree of ``n`` events has ``2 ** n`` states, each a set of events that
have occurred. ``Counted`` goes through them all, so what it adds up is
never less than nothing and nothing cancels: each right answer has a
double's digits, however small it is. Trees whose events are repaired are
followed from state to state (``chain.Chain``).
"""

import itertools
import math

import mpmath
import numpy as np
from scipy.special import ndtri

from repyability import BetaFactor, CCFGroup, FaultTree, error_factor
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
