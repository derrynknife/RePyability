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

from repyability import FaultTree, error_factor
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
