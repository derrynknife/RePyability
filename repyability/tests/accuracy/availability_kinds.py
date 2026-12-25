"""A diagram's availability by its named kinds, and what a repair's own
delay before work starts does over time."""

import functools
import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import surpyval as surv

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.any_life import a_shape
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.repairable import (
    FAR,
    HOW,
    SHAPES,
    a_life,
    a_time,
    an_interval,
    compared,
    drawn_times,
)
from repyability.tests.accuracy.shared import estimated
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    problem,
)
from repyability.tests.accuracy.systems import Stages, System, Unit

KINDS = ("inherent", "achieved", "operational")
ONE = [("s", "a"), ("a", "t")]
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def every_kind(rbd, right):
    """The kinds of ``rbd``, against ``right[kind][item]``, each an item's
    share of the time up, share down, and outages per unit time (the system
    is the item None)."""
    kinds = functools.cache(rbd.availability_kinds)

    def said(kind, item, name):
        whose = kinds().system if item is None else kinds().nodes[item]
        return getattr(getattr(whose, kind), name)

    for kind, items in right.items():
        for item, (up, down, outages) in items.items():
            values = {"availability": up, "unavailability": down}
            if outages > SMALLEST:
                values["mean_up_time"] = up / outages
                values["mean_down_time"] = down / outages
            for name, value in values.items():
                yield Answer(
                    f"RepairableRBD.availability_kinds {name}",
                    functools.partial(said, kind, item, name),
                    value,
                )


@problem(
    "published: US Department of Defense, DoD 3235.1-H, Test and Evaluation "
    "of System Reliability, Availability and Maintainability: A Primer, 3rd "
    "edition, March 1982, Case Study 4-2, pages 4-10 and 4-11"
)
def the_primer_s_case():
    """In 5,000 hours of operation, a failure every 50, each half an hour to
    repair after about 20 hours of delay, and 10 hours of planned work in
    every 1,000 hours: 5000 / 5050, 5000 / 5100 and, with no time standing
    by, 5000 / 7100."""
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Exponential.from_params([1 / 50]),
                "repairability": surv.ExactEventTime.from_params([0.5]),
                "repair_delay": 20.0,
                # Reached by one unit in 21, so once in 1,000 hours.
                "preventive": {
                    "interval": 50 * math.log(21),
                    "duration": 10.0,
                },
            }
        },
    )
    totals = {
        "inherent": (5050, 100),
        "achieved": (5100, 105),
        "operational": (7100, 105),
    }
    right = {
        kind: (5000 / total, (total - 5000) / total, outages / total)
        for kind, (total, outages) in totals.items()
    }
    yield from every_kind(
        rbd,
        {kind: {None: each, "a": each} for kind, each in right.items()},
    )


@problem("closed form: a birth and death chain of the units down")
def a_crew_between_two():
    """Two alike units and one crew, whose waits for it are in the
    operational availability alone."""
    lam, mu = 1 / 400, 1 / 30
    unit = {
        "reliability": surv.Exponential.from_params([lam]),
        "repairability": surv.Exponential.from_params([mu]),
    }
    rbd = RepairableRBD(PARALLEL, {"a": unit, "b": unit}, repair_crews=1)
    right = {}
    for kind, last in zip(KINDS, (2 * mu, 2 * mu, mu)):
        one = 2 * lam / mu
        two = one * lam / last
        total = 1 + one + two
        node = (one / 2 + two) / total
        right[kind] = {
            None: (1 - two / total, two / total, one * lam / total),
            "a": (1 - node, node, lam * (1 - node)),
        }
    yield from every_kind(rbd, right)


@problem("closed form")
def a_delay_for_some_of_the_failures():
    """One failure in five waits 48 hours for its part, the others not at
    all, and then a hidden failure's wait for its test."""
    waits = surv.MixtureModel.from_params(
        surv.ExactEventTime, [[0.0], [48.0]], [0.8, 0.2]
    )
    unit = {
        "reliability": surv.Weibull.from_params([1000.0, 2.0]),
        "repairability": surv.LogNormal.from_params([1.0, 0.5]),
    }
    mean, repair = 500 * math.sqrt(math.pi), math.exp(1.125)
    right = {}
    for kind, down in zip(KINDS, (repair, repair, 9.6 + repair)):
        total = mean + down
        each = mean / total, down / total, 1 / total
        right[kind] = {None: each, "a": each}
    rbd = RepairableRBD(ONE, {"a": {**unit, "repair_delay": waits}})
    yield from every_kind(rbd, right)
    # At 1 in 1,000 hours, tested every 100 and repaired at the test.
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Exponential.from_params([1e-3]),
                "repairability": "instant",
                "inspection": {"interval": 100.0},
            }
        },
    )
    fails = -math.expm1(-0.1)
    hidden = 1 - fails / 0.1, 1 - (1 - fails / 0.1), fails / 100
    right = {kind: {None: (1.0, 0.0, 1e-3)} for kind in KINDS[:2]}
    right["operational"] = {None: (hidden[1], hidden[0], hidden[2])}
    yield from every_kind(rbd, right)


@dataclass(frozen=True)
class Waiting(Unit):
    """A unit each of whose repairs waits for a ``delay`` first, which always
    takes some time: in the state ``("wait", stage)``, and then as any
    other."""

    delay: Optional[Stages] = None

    def spec(self, step: float) -> dict:
        spec = super().spec(step)
        if self.delay is not None:
            spec["repair_delay"] = self.delay.model()
        return spec

    @property
    def mended_at_once(self) -> float:
        return super().mended_at_once if self.delay is None else 0.0

    def under_repair(self):
        if self.delay is None:
            return super().under_repair()
        return [(c, ("wait", s), {}) for c, s in self.delay.begins()]

    def mending(self):
        if self.delay is None:
            return super().mending()
        return self.under_repair()

    def moves(self, state):
        if state[0] != "wait":
            return super().moves(state)
        rate, (route, left) = self.delay.rate(state[1]), state[1]
        if left > 1:
            return [(rate, ("wait", (route, left - 1)), {})]
        return [(rate * c, s, more) for c, s, more in super().mending()]


@drawn(HOW)
def units_that_wait(rng):
    """Up to three units, most with a delay before their repairs: every
    value over time and in the long run."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        delay = a_time(rng, mean * 10 ** rng.uniform(-5, -0.3), 2)
        units[name] = Waiting(
            a_life(rng, mean, 3),
            a_time(rng, mean * 10 ** rng.uniform(-5, -0.3), 2),
            delay=delay if rng.random() < 0.8 else None,
        )
    system = System(units, edges, votes, step=1 / 64)
    yield from compared(system, drawn_times(rng, FAR, system.step))


@drawn(HOW)
def the_kinds_of_a_system(rng):
    """Units that wait for their repairs, some replaced on dates in a drawn
    time, and some with failures hidden until a test: each kind against the
    chain of the system without what it leaves out."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = an_interval(rng, mean)
    units = {}
    for name in names:
        one = functools.partial(a_time, rng, most=2, one=True)
        unit = Waiting(
            a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True),
            one(mean * 10 ** rng.uniform(-4, -1)),
            delay=one(mean * 10 ** rng.uniform(-4, -0.5)),
        )
        what = 1.0 if unit.life.at_once else rng.random()
        if what < 0.6:  # neither of these takes units dead on arrival
            time = one(every * 10 ** rng.uniform(-4, -1))
            again = every * int(rng.integers(1, 3))
            unit = replace(unit, replaced=(again, time))
        elif what < 0.75 and len(names) < 3:
            unit = replace(unit, tested=(every, every, None, 1.0, 1))
        units[name] = unit

    def without(unit, kind):
        """The unit with what a kind leaves out taking no time."""
        if kind == "operational":
            return unit
        unit = replace(unit, delay=None, tested=None)
        if kind == "inherent" and unit.replaced:
            unit = replace(unit, replaced=(unit.replaced[0], None))
        return unit

    right = {}
    for kind in KINDS:
        system = System(
            {name: without(unit, kind) for name, unit in units.items()},
            edges,
            votes,
        )
        period = system.period
        ever = system.chain().long_run(
            system.step, period, system.schedule(period or 0)
        )

        def shares(downtime, *outages):
            down = ever.get(downtime, 0.0)
            return 1 - down, down, sum(ever.get(o, 0.0) for o in outages)

        right[kind] = {None: shares("downtime", "failures", "planned outages")}
        for name, unit in system.units.items():
            off = [(name, "failures")]
            if unit.replaced and unit.replaced[1]:
                off.append((name, "preventive"))
            right[kind][name] = shares((name, "downtime"), *off)
    yield from every_kind(System(units, edges, votes).rbd(), right)


def total_by(t, first, second):
    """The chance that a time of the law ``first`` and then one of the law
    ``second`` are over by ``t``: Gauss points on even steps of the
    logarithm of the first's length, and of what is left of ``t``."""
    x, w = np.polynomial.legendre.leggauss(12)
    edges = np.linspace(math.log(1e-30 * t), math.log(0.5 * t), 240)
    half = 0.5 * np.diff(edges)[:, None]
    near = np.exp(edges[:-1, None] + half + half * x)
    weight = half * w * near
    low = 1e-30 * t
    return float(
        first.cdf(low) * second.cdf(t)
        + (weight * first.pdf(near) * second.cdf(t - near)).sum()
        + (weight * first.pdf(t - near) * second.cdf(near)).sum()
    )


@drawn("an integral over the delay, by quadrature")
def back_after_a_delay(rng):
    """A unit that has just failed: the chance that a delay and a repair of
    any shapes (Weibull, lognormal, gamma), some with a least length or no
    delay for a share, are over by a time. (Its life is so long that a
    second failure has no part in it.)"""
    mean = 10.0 ** rng.uniform(-2, 2)
    models, laws = [], []
    for size in (mean, mean * 10 ** rng.uniform(-3, 3)):
        kind, params, law = a_shape(rng, size)
        laws.append(law)
        models.append((kind, params))
    offset = float(mean * rng.uniform(0.1, 2)) if rng.random() < 0.4 else 0.0
    share = float(rng.uniform(0.01, 0.5)) if rng.random() < 0.4 else 0.0
    (kind, params), (last, its) = models
    delay = kind.from_params(params, gamma=offset, f0=share)
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Exponential.from_params([1e-9 / mean]),
                "repairability": last.from_params(its),
                "repair_delay": delay,
            }
        },
    )
    both = laws[0].mean() + laws[1].mean()
    t = offset + both * 10 ** rng.uniform(-2, 0.5, 4)
    right = [
        share * laws[1].cdf(x)
        + (1 - share) * total_by(x - offset, laws[0], laws[1])
        for x in t
    ]
    state = {"a": NodeState(alive=False, down_for=0.0)}
    yield Answer(
        "RepairableRBD.point_availability",
        lambda: rbd.point_availability(t, state=state),
        right,
    )


@drawn("closed form, to 40 digits")
def a_fixed_delay(rng):
    """A unit of an exponential life and repair after a fixed delay, up to
    twice as long as which it has failed and come back once at most."""
    life = 1000 * math.exp(rng.uniform(-1, 1))
    repair = life * 10 ** rng.uniform(-5, -0.1)
    delay = life * 10 ** rng.uniform(-5, 0)
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Exponential.from_params([1 / life]),
                "repairability": surv.Exponential.from_params([1 / repair]),
                "repair_delay": delay,
            }
        },
    )
    t = np.sort(delay * np.r_[1.0, rng.uniform(0.05, 1.95, 7)])
    right = []
    with mpmath.workdps(40):
        lam, mu, d = (mpmath.mpf(v) for v in (1 / life, 1 / repair, delay))
        for x in map(mpmath.mpf, t):
            down = -mpmath.expm1(-lam * x)
            if x > d:
                # Failed, waited, repaired and not failed since: the time of
                # the life and what is left of the second, less the repair.
                past, fast = x - d, mu - lam
                back = (fast * past - 1) * mpmath.exp(-lam * past)
                back += mpmath.exp(-mu * past)
                down -= lam * mu * back / fast**2
            right.append(float(down))
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        right,
    )
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        (delay + repair) / (life + delay + repair),
    )


@drawn(HOW)
def a_crew_asked_for_after_the_delay(rng):
    """Three alike units and one crew, which each asks for once its delay is
    over and which takes them in turn: the simulated downtime, from new, and
    from one just failed and one that may not start."""
    lam = 1e-3
    delay, repair = (1 / (1000 * 10 ** rng.uniform(-2, -0.5)) for _ in "ab")

    # A state is how many units wait out their delay and how many ask for
    # the crew or have it.
    def moves(state):
        waits, asks = state
        up = 3 - waits - asks
        yield up * lam, (waits + 1, asks), {}
        yield waits * delay, (waits - 1, asks + 1), {}
        if asks:
            yield repair, (waits, asks - 1), {}

    def gains(state):
        return {"downtime": float(sum(state) >= 2)}

    unit = {
        "reliability": surv.Exponential.from_params([lam]),
        "repairability": surv.Exponential.from_params([repair]),
        "repair_delay": surv.Exponential.from_params([delay]),
    }
    names, edges, votes = SHAPES["two of three"]
    rbd = RepairableRBD(
        edges,
        dict.fromkeys(names, unit) | dict.fromkeys(votes, PerfectReliability),
        k=votes,
        repair_crews=1,
    )
    starts = float(rng.uniform(0.2, 0.8))
    called = {
        names[0]: NodeState(alive=False),
        names[1]: NodeState(start_probability=starts),
    }
    for end, state, begun in (
        (5000, None, {(0, 0): 1.0}),
        (500, called, {(1, 0): starts, (2, 0): 1 - starts}),
    ):
        chain = Chain(begun, moves, gains)
        run = rbd.availability(
            float(end),
            mc_samples=500,
            seed=1,
            control_variate=False,
            state=state,
        )
        yield estimated(
            "RepairableRBD.availability mean_availability",
            run.mean_availability_interval(),
            1 - chain.follow([end]).count("downtime")[0] / end,
        )
