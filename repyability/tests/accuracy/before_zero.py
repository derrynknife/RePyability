"""Lives and repairs that could end before 0: a negative offset, or a Normal.

A unit cannot fail before it is put in, so what the model puts below 0 is a
unit dead on arrival, and a repair of no time. The right answers come from
that: the law's own survival function from 0 on, integrated by
quadrature, with the rest at 0 (``Past``).
"""

import functools
from typing import Any

import numpy as np
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    FaultTree,
    Network,
    NonRepairable,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
    StandbyModel,
)
from repyability.tests.accuracy.any_life import a_shape
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.transform import Repaired, Shape, agreed

SUMS = "the survival function from 0 on, by quadrature"

#: The offsets, as shares of the mean life.
OFFSETS = (0.01, 0.3)


class Past:
    """What is left of the times of a scipy ``law`` that last past
    ``start``."""

    def __init__(self, law, start: float):
        self.law, self.start = law, start
        self.share = float(law.sf(start))

    def sf(self, t):
        return self.law.sf(self.start + np.asarray(t)) / self.share

    def cdf(self, t):
        t = np.asarray(t, dtype=float)
        gone = self.law.cdf(self.start + t) - self.law.cdf(self.start)
        return gone / self.share

    def pdf(self, t):
        return self.law.pdf(self.start + np.asarray(t)) / self.share

    def ppf(self, p):
        return self.isf(1.0 - np.asarray(p, dtype=float))

    def isf(self, p):
        return self.law.isf(np.asarray(p) * self.share) - self.start

    def mean(self) -> float:
        return whole(self.sf, self)


def whole(sf, past, until: float = np.inf) -> float:
    """The integral of ``sf`` from 0 on (to ``until``), in pieces between
    the quantiles of ``past``."""
    ends = past.isf(10.0 ** -np.arange(0.0, 15.0))
    ends = np.r_[0.0, past.isf([0.999, 0.99, 0.9, 0.7, 0.5, 0.3]), ends[1:]]
    ends = np.unique(np.minimum(ends, until))
    return sum(
        quad(lambda t: float(sf(t)), a, b, epsabs=0.0, epsrel=1e-10)[0]
        for a, b in zip(ends[:-1], ends[1:])
    )


def before_zero(rng, mean: float) -> tuple:
    """A surpyval model that may end before 0, with its ``Shape``."""
    kind, params, law = a_shape(rng, mean, spread=1.5)
    early = mean * float(rng.choice(OFFSETS))
    given: Any = kind.from_params(params, gamma=-early)
    past = Past(law, early)
    return given, Shape(past, at_once=1.0 - past.share)


def lasts(shape: Shape):
    """The survival function of a ``Shape`` with no offset."""
    return lambda t: (1.0 - shape.at_once) * shape.law.sf(t)


@drawn("closed-form Laplace transforms, turned back into time (transform)")
def a_repaired_unit(rng):
    """Its values over time, in the long run, and simulated."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    model, life = before_zero(rng, mean)
    repair, mend = before_zero(rng, mean * 10 ** rng.uniform(-3, 0))
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": model, "repairability": repair}},
    )
    cycle = life.mean + mend.mean
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        mend.mean / cycle,
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        1 / cycle,
    )
    t = np.sort(mean * 10 ** rng.uniform(-2, 1, 5))
    unit = Repaired(life, mend, 0.0)
    down, _, failures, downtime = agreed(
        unit.values(t), unit.values(t, other=True), rtol=1e-5
    )
    keep = np.isfinite(down + failures + downtime)  # those it can say
    t, down, failures, downtime = (
        each[keep] for each in (t, down, failures, downtime)
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        down,
    )
    events = functools.cache(lambda: rbd.expected_events(t))
    yield Answer(
        "RepairableRBD.expected_events node_failures",
        lambda: events().node_failures["a"],
        failures,
    )
    yield Answer(
        "RepairableRBD.expected_events system_downtime",
        lambda: events().system_downtime,
        downtime,
        whole=t,
    )


@drawn(SUMS + ", and a sum over the tests")
def a_tested_unit(rng):
    """One whose failures only tests show, repaired in a fixed time."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    model, life = before_zero(rng, mean)
    lives = lasts(life)
    every = mean * float(rng.uniform(0.05, 1.0))
    mend = every * float(rng.uniform(0.0, 0.9))
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": model,
                "repairability": surv.ExactEventTime.from_params([mend]),
                "inspection": {"interval": every},
            }
        },
    )
    # From one test that finds it failed to the next: put in ``mend`` after
    # the one, it is found by the first past its life.
    last = float(life.law.isf(1e-15))
    passed = lives(every * np.arange(1, int(last / every) + 3) - mend).sum()
    cycle = every * (1.0 + float(passed))
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        1.0 - life.mean / cycle,
    )
    t = every * np.sort(rng.uniform(0.0, 1.0, 4))
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        life.at_once + (1.0 - life.at_once) * life.law.cdf(t),
    )


@drawn(SUMS)
def parts_and_their_systems(rng):
    """A pair in a diagram, a network, a fault tree and a mission, and a
    part replaced at an age."""
    (one, first), (two, second) = (
        before_zero(rng, 1000 * np.exp(rng.uniform(-0.5, 0.5)))
        for _ in range(2)
    )
    a, b = lasts(first), lasts(second)
    longest = max((first, second), key=lambda s: float(s.law.isf(1e-14)))

    def either(t):
        return a(t) + b(t) - a(t) * b(t)

    pair = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    rbd = NonRepairableRBD(pair, {"a": one, "b": two})
    mttf = whole(either, longest.law)
    yield Answer("NonRepairableRBD.mean", rbd.mean, mttf)
    yield Answer(
        "NonRepairableRBD.node_mttf", lambda: rbd.node_mttf()["a"], first.mean
    )
    drawn_lives = functools.cache(
        lambda: rbd.random(20_000, seed=int(rng.integers(1 << 30)))
    )
    yield Answer(
        "NonRepairableRBD.random",
        lambda: float(np.mean(drawn_lives())),
        mttf,
        standard_error=lambda _: float(np.std(drawn_lives()) / 20_000**0.5),
    )
    net = Network(
        {"a": ("x", "y", one), "b": ("x", "y", two)}, source="x", target="y"
    )
    yield Answer("Network.mean", net.mean, mttf)
    t = 1000 * float(rng.uniform(0.01, 1.5))
    tree = FaultTree({"top": ("and", ["a", "b"])}, {"a": one, "b": two})
    yield Answer(
        "FaultTree.top_event_probability",
        lambda: tree.top_event_probability(t),
        1 - either(t),
    )
    alone = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": one})
    mission = PhasedMission([("out", t, rbd), ("back", t, alone)])
    yield Answer("PhasedMission.reliability", mission.reliability, a(2 * t))
    # A cold spare: the second starts as the first fails.
    cold = StandbyModel([one, two])
    seen = quad(
        lambda u: float(b(t - u) * first.law.pdf(u)),
        0.0,
        t,
        epsabs=0.0,
        epsrel=1e-10,
        limit=500,
        points=[t * 1e-3, t * 0.1, t * 0.9, t * 0.999],
    )[0]
    yield Answer(
        "StandbyModel.sf",
        lambda: float(np.ravel(cold.sf(t))[0]),
        a(t) + first.at_once * b(t) + (1 - first.at_once) * seen,
    )
    part = NonRepairable(one, surv.ExactEventTime.from_params([5.0]))
    part.set_costs_planned_and_unplanned(1.0, 5.0)
    yield Answer(
        "NonRepairable.avg_replacement_time",
        lambda: part.avg_replacement_time(t),
        whole(a, first.law, t),
    )
    yield Answer(
        "NonRepairable.cost_rate",
        lambda: part.cost_rate(t),
        (5.0 - 4.0 * a(t)) / whole(a, first.law, t),
    )
