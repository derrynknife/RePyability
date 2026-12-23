"""Repaired units whose lives and repairs have any shape (Weibull,
lognormal, gamma; dead on arrival, never failing, with an offset), alone
and in diagrams."""

import functools
import math
from itertools import product

import numpy as np
import surpyval as surv
from scipy import stats

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.repairable import SHAPES
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import System
from repyability.tests.accuracy.transform import Repaired, Shape, agreed

HOW = "closed-form Laplace transforms, turned back into time (transform)"


def a_shape(rng, mean, spread=3.0):
    """A law of the ``mean`` given, of a kind and a spread drawn (up to
    ``spread``): its surpyval model's class and parameters, and scipy's."""
    kind = rng.choice(["Weibull", "LogNormal", "Gamma"])
    wide = float(np.exp(rng.uniform(np.log(0.15), np.log(spread))))
    if kind == "LogNormal":
        sigma = np.sqrt(np.log1p(wide**2))
        mu = np.log(mean) - sigma**2 / 2
        return (
            surv.LogNormal,
            [mu, sigma],
            stats.lognorm(sigma, scale=np.exp(mu)),
        )
    if kind == "Gamma":
        k = 1 / wide**2
        return surv.Gamma, [k, k / mean], stats.gamma(k, scale=mean / k)
    shape = float(np.interp(-wide, *_weibull_spreads()))
    scale = mean / stats.weibull_min(shape).mean()
    return surv.Weibull, [scale, shape], stats.weibull_min(shape, scale=scale)


@functools.cache
def _weibull_spreads():
    """The spread (less it, rising) at each Weibull shape."""
    shapes = np.linspace(0.38, 9.0, 4000)
    return [
        -(stats.weibull_min(b).std() / stats.weibull_min(b).mean())
        for b in shapes
    ], shapes


def a_life(rng, mean, at_once=True):
    """A life with, at times, a share dead on arrival or never failing, or
    an offset: the surpyval model and its ``Shape``."""
    kind, params, law = a_shape(rng, mean)
    given, shares, what = {}, {}, rng.random()
    if what < 0.15 and at_once:
        shares["at_once"] = given["f0"] = float(rng.uniform(0.01, 0.5))
    elif what < 0.3:
        shares["never"] = float(rng.uniform(0.01, 0.5))
        given["lfp_p"] = 1 - shares["never"]
    elif what < 0.45:
        shares["offset"] = given["gamma"] = float(mean * rng.uniform(0.05, 1))
    return kind.from_params(params, **given), Shape(law, **shares)


def a_repair(rng, mean):
    """A repair's model and its ``Shape`` (None: in no time)."""
    if rng.random() < 0.1:
        return "instant", None
    kind, params, law = a_shape(rng, mean)
    return kind.from_params(params), Shape(law)


@drawn(HOW)
def one_unit(rng):
    """One unit from new or from an age: every value over time."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    model, life = a_life(rng, mean)
    repair, mend = a_repair(rng, mean * 10 ** rng.uniform(-5, 0))
    age = float(mean * rng.uniform(0.1, 1.5)) if rng.random() < 0.4 else 0.0
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": model, "repairability": repair}},
    )
    t = np.sort(mean * 10 ** rng.uniform(-3, 1.5, 6))
    unit = Repaired(life, mend, age)
    down, _, failures, downtime = agreed(
        unit.values(t), unit.values(t, other=True), rtol=1e-5
    )
    keep = np.isfinite(down + failures + downtime)  # those it can say
    t, down, failures, downtime = (
        each[keep] for each in (t, down, failures, downtime)
    )
    state = {"a": NodeState(age=age)} if age else None
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t, state=state),
        down if mend else np.zeros(len(t)),
    )
    events = functools.cache(lambda: rbd.expected_events(t, state=state))
    said = "RepairableRBD.expected_events "
    yield Answer(
        said + "node_failures", lambda: events().node_failures["a"], failures
    )
    if mend:
        yield Answer(
            said + "system_downtime",
            lambda: events().system_downtime,
            downtime,
        )
        yield Answer(
            "RepairableRBD.mission_unavailability",
            lambda: rbd.mission_unavailability(t, state=state),
            downtime / t,
        )
    if mend and not life.never:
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


def integrals(values, edges, rtol=1e-4):
    """The integral of each row of ``values(t)`` from the first of
    ``edges`` to the last: by Gauss's rule of 8 points on the pieces
    between them, each halved until its values are a polynomial that the
    rule integrates exactly, to ``rtol`` of the whole."""
    x, w = np.polynomial.legendre.leggauss(8)
    last = np.polynomial.legendre.legvander(x, 7)[:, 6:] * w[:, None] * 7.5
    pieces, done = np.column_stack([edges[:-1], edges[1:]]), 0.0
    while len(pieces):
        half = 0.5 * np.diff(pieces, axis=1)
        at = values((pieces[:, :1] + half * (1 + x)).ravel())
        at = at.reshape(len(at), len(pieces), len(x))
        each = (at @ w) * half[:, 0]
        rough = np.abs(at @ last).sum(axis=2) * half[:, 0]
        whole = np.abs(done + each.sum(axis=1))
        fine = (rough <= rtol * whole[:, None]).all(axis=0)
        done = done + each[:, fine].sum(axis=1)
        rest = pieces[~fine]
        middle = rest.mean(axis=1)
        pieces = np.concatenate(
            [
                np.column_stack([rest[:, 0], middle]),
                np.column_stack([middle, rest[:, 1]]),
            ]
        )
    return done


@drawn(HOW + ", and every combination of the units up and down")
def systems(rng):
    """Two or three such units in a diagram, from new, over one window:
    the system's values, from its units' at every moment of it."""
    shape = rng.choice([name for name in SHAPES if name != "one"])
    names, edges, votes = SHAPES[shape]
    nodes, units = {}, {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        repair, mend = a_repair(rng, mean * 10 ** rng.uniform(-4, 0))
        model, life = a_life(rng, mean, at_once=mend is not None)
        nodes[name] = {"reliability": model, "repairability": repair}
        units[name] = Repaired(life, mend)
    nodes |= {vote: PerfectReliability for vote in votes}
    rbd = RepairableRBD(edges, nodes, k=votes)
    end = float(1000 * 10 ** rng.uniform(-1.5, 1))
    system = System(dict.fromkeys(names), edges, votes)

    def chance_down(chances):
        """The system's chance of being down, from each unit's."""
        total = 0.0
        for state in product([True, False], repeat=len(names)):
            if not system.works({n for n, up in zip(names, state) if up}):
                total = total + math.prod(
                    1 - chances[n] if up else chances[n]
                    for n, up in zip(names, state)
                )
        return total

    def values(t, other):
        """The system's chance of being down and its failures per unit
        time, from each unit's."""
        down, rate = {}, {}
        for name, unit in units.items():
            q, rate[name], *_ = unit.values(t, other)
            down[name] = q if unit.repair else 0 * q
        failures = sum(
            (chance_down({**down, n: 1.0}) - chance_down({**down, n: 0.0}))
            * rate[n]
            for n in names
        )
        return np.array([chance_down(down), failures])

    # Pieces close together near 0, and one starting where a unit first can
    # fail.
    begins = [u.life.offset for u in units.values() if u.life.offset < end]
    pieces = np.unique(np.r_[end * np.linspace(0, 1, 9) ** 4, begins])
    dead = chance_down({n: u.life.at_once for n, u in units.items()})

    def right(other):
        downtime, failures = integrals(
            functools.partial(values, other=other), pieces
        )
        now = values(np.array([end]), other)[0, 0]
        # (Those dead on arrival fail at 0, all at once.)
        return [now, downtime / end, dead + failures]

    given = {
        "RepairableRBD.point_unavailability": (
            lambda: rbd.point_unavailability(end)
        ),
        "RepairableRBD.mission_unavailability": (
            lambda: rbd.mission_unavailability(end)
        ),
        "RepairableRBD.expected_events system_failures": (
            lambda: rbd.expected_events(end).system_failures
        ),
    }
    for result, value in zip(
        given, agreed(right(False), right(True), rtol=1e-4)
    ):
        if np.isfinite(value):  # one it can say
            yield Answer(result, given[result], value)
