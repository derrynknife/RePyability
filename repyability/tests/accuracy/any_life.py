"""Repaired units whose lives and repairs have any shape (Weibull,
lognormal, gamma; dead on arrival, never failing, with an offset), alone
and in diagrams."""

import functools
import math
from dataclasses import replace
from itertools import product

import numpy as np
import surpyval as surv
from scipy import stats

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.repairable import SHAPES
from repyability.tests.accuracy.standard import Answer, drawn, within
from repyability.tests.accuracy.systems import System
from repyability.tests.accuracy.transform import Repaired, Shape, agreed
from repyability.tests.accuracy.unrepaired import (
    slopes_beside,
    some_shares,
    weibull_shape,
)

HOW = "closed-form Laplace transforms, turned back into time (transform)"

#: How far a number is moved for a slope, as a share of its size.
STEP = 2e-3


def a_shape(rng, mean, spread=3.0, least=0.1):
    """A law of the ``mean`` given, of a kind and a spread drawn from a
    life's range (from ``least`` to ``spread``): its surpyval model's class and
    parameters, and scipy's."""
    kind = rng.choice(["Weibull", "LogNormal", "Gamma"])
    wide = min(spread, max(least, within(rng, "spread of a life")))
    if kind == "LogNormal":
        sigma = np.sqrt(np.log1p(wide**2))
        given = surv.LogNormal, [np.log(mean) - sigma**2 / 2, sigma]
    elif kind == "Gamma":
        k = 1 / wide**2
        given = surv.Gamma, [k, k / mean]
    else:
        shape = weibull_shape(wide)
        given = surv.Weibull, [mean / stats.weibull_min(shape).mean(), shape]
    return *given, law_of(*given)


def law_of(kind, params):
    """scipy's law of a surpyval class and its parameters."""
    first, second = params
    if kind is surv.LogNormal:
        return stats.lognorm(second, scale=np.exp(first))
    if kind is surv.Gamma:
        return stats.gamma(first, scale=1 / second)
    return stats.weibull_min(second, scale=first)


def a_life(rng, mean, at_once=True, least=0.1):
    """A life with, at times, a share dead on arrival, one never failing or
    an offset, or several of these: the surpyval model and its ``Shape``."""
    kind, params, law = a_shape(rng, mean, least=least)
    given, shares = {}, some_shares(rng)
    if not at_once:
        shares.pop("at_once", None)
    if shares.get("at_once"):
        given["f0"] = shares["at_once"]
    if shares.get("never"):
        given["lfp_p"] = 1 - shares["never"]
    # (What is dead on arrival fails before the wait that Repaired leaves out.)
    if rng.random() < 0.15 and not shares.get("at_once"):
        shares["offset"] = given["gamma"] = float(mean * rng.uniform(0.05, 1))
    return kind.from_params(params, **given), Shape(law, **shares)


def a_repair(rng, mean, least=0.1):
    """A repair's model and its ``Shape`` (None: in no time)."""
    if rng.random() < 0.1:
        return "instant", None
    kind, params, law = a_shape(rng, mean, least=least)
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
    t = np.sort(mean * 10 ** rng.uniform(-4, 1.5, 6))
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
        if 0.5 < life.law.std() / life.law.mean() < 1.2:
            # Neither in step for long nor with ages of a thousand lives: it
            # has settled by a hundred.
            yield Answer(
                "RepairableRBD.point_unavailability",
                lambda: rbd.point_unavailability(100 * mean, state=state),
                mend.mean / cycle,
            )


def numbers_of(model, shape):
    """The numbers of a surpyval ``model`` of a ``shape``, by their names:
    what each is moved in proportion to (1 for the mean of a logarithm), and
    the shape with it moved by a share of that."""
    kind, params = model.dist, np.array(model.params, dtype=float)

    def law(i, size, by):
        each = params + by * size * (np.arange(len(params)) == i)
        return replace(shape, law=law_of(kind, each))

    found = {}
    for i, name in enumerate(kind.parameter_names):
        size = 1.0 if name == "mu" else params[i]
        found[name] = size, functools.partial(law, i, size)
    if shape.at_once:
        found["f0"] = shape.at_once, lambda by: replace(
            shape, at_once=shape.at_once * (1 + by)
        )
    if shape.never > 0.01:  # and so cannot be moved past all of them
        found["lfp_p"] = 1 - shape.never, lambda by: replace(
            shape, never=1 - (1 - shape.never) * (1 + by)
        )
    return found


@drawn(HOW)
def one_unit_moved(rng):
    """How far one unit's unavailability moves with each number of its life
    and its repair, from when a failure is next to impossible on."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    models, shapes = {}, {}
    for role, drawn_one in {
        "reliability": a_life(rng, mean, least=0.25),
        "repairability": a_repair(rng, mean * 10 ** rng.uniform(-5, 0), 0.25),
    }.items():
        models[role], shapes[role] = drawn_one
    if not shapes["repairability"]:
        return
    age = float(mean * rng.uniform(0.1, 1.5)) if rng.random() < 0.3 else 0.0
    t = np.sort(mean * 10 ** rng.uniform(-3, 1.2, 3))

    def down(role, shape, other):
        both = {**shapes, role: shape}
        return Repaired(*both.values(), age).values(t, other)[0]

    asked, sizes, right = [], [], []
    for role, model in models.items():
        for name, (size, moved) in numbers_of(model, shapes[role]).items():
            asked.append(f"{role}.{name}")
            sizes.append(size)
            # By the differences of four points, in proportion.
            ways = [
                sum(
                    share * down(role, moved(by * STEP), other)
                    for by, share in ((1, 8), (-1, -8), (2, -1), (-2, 1))
                )
                / (12 * STEP)
                for other in (False, True)
            ]
            right.append(agreed(*ways, rtol=1e-4))
    now = Repaired(*shapes.values(), age).values(t)[0]
    keep = np.isfinite(right).all(axis=0)  # those it can say
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": models})
    state = {"a": NodeState(age=age)} if age else None

    def given():
        found = rbd.parameter_sensitivity(x=t, state=state)["a"]
        return [-size * found[n][keep] for n, size in zip(asked, sizes)]

    slopes = np.array(right)[:, keep]
    yield Answer(
        "RepairableRBD.parameter_sensitivity any life",
        given,
        slopes,
        size=slopes_beside(slopes, now[keep], 1e-2),
    )


def integrals(values, edges, rtol=1e-4):
    """The integral of each row of ``values(t)`` from the first of
    ``edges`` to the last: by Gauss's rule of 8 points on the pieces
    between them, each halved until its values are a polynomial that the
    rule integrates exactly, to ``rtol`` of the whole; not a number where
    that takes too many of them."""
    x, w = np.polynomial.legendre.leggauss(8)
    last = np.polynomial.legendre.legvander(x, 7)[:, 6:] * w[:, None] * 7.5
    pieces, done, taken = np.column_stack([edges[:-1], edges[1:]]), 0.0, 0
    while len(pieces):
        taken += len(pieces)
        if taken > 40:
            return np.full(np.shape(done), np.nan)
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


def _failed(life, t):
    """The chance that a new unit of ``life`` has failed by each ``t`` (one
    dead on arrival has by 0; 0 before it is put in)."""
    ends = 1 - life.at_once - life.never
    by = life.at_once + ends * life.law.cdf(t - life.offset)
    return np.where(t >= 0, by, 0.0)


def _failed_time(life, times):
    """The integral of ``_failed`` from 0 to each of ``times`` (0 for one
    before 0): by Gauss's rule of 16 points on cells between them and the
    life's quantiles."""
    chances = np.r_[10.0 ** np.arange(-15, -1), np.arange(0.02, 0.5, 0.02)]
    bends = np.r_[
        life.law.ppf(chances), life.law.isf(chances), *life.law.support()
    ]
    past = np.maximum(times, 0.0)
    cells = np.unique(
        np.r_[0.0, past.ravel(), life.offset + np.r_[0.0, bends]]
    )
    cells = cells[cells <= past.max()]
    x, w = np.polynomial.legendre.leggauss(16)
    half = 0.5 * np.diff(cells)
    at = cells[:-1, None] + half[:, None] * (1 + x)
    total = np.r_[0.0, np.cumsum(_failed(life, at) @ w * half)]
    return total[np.searchsorted(cells, past)]


@drawn("sums over the tests, one of which puts in each new unit")
def a_tested_life(rng):
    """One unit of a life of any shape, or with a hard limit at both ends,
    tested and renewed in no time: in the long run, and from new."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    model, life = a_life(rng, mean)
    if rng.random() < 0.3:
        wide = float(mean * rng.uniform(0.1, 0.57) * math.sqrt(3))
        ends = [mean - wide, mean + wide]
        model = surv.Uniform.from_params(ends)
        life = Shape(stats.uniform(ends[0], 2 * wide))
    every = float(life.mean * 10 ** rng.uniform(-2, 1))
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": model,
                "repairability": "instant",
                "inspection": {"interval": every},
            }
        },
    )

    # The long run: a cycle lasts a test more for each that finds it up.
    tests, k, size = 1.0, 1, 1000
    while not life.never:
        up = 1 - life.at_once
        up = up * life.law.sf(every * np.arange(k, k + size) - life.offset)
        tests, k, size = tests + float(up.sum()), k + size, 2 * size
        if k * every * up[-1] < 1e-8 * life.mean:
            break
    cycle = math.inf if life.never else tests * every
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        1 / cycle,
    )
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        0.0 if life.never else 1 - life.mean / cycle,
    )

    # From new: the chance that each test puts in a new unit, and what each
    # unit put in has done by the end.
    end = float(life.mean * 10 ** rng.uniform(-1.5, 1))
    count = int(end // every)
    by = _failed(life, every * np.arange(count + 2))
    found = np.diff(by, prepend=0.0)  # at its first test, its second, ...
    found[1] += found[0]
    put = np.r_[1.0, np.zeros(count)]
    for j in range(1, count + 1):
        put[j] = put[:j] @ found[j:0:-1]
    left = end - every * np.arange(count + 1)
    last = np.floor(left / every).astype(int)  # its last test before the end
    seen = np.r_[0.0, by[1:]]
    failures = put @ np.where(left > 0, _failed(life, left), 0.0)
    down = put @ (_failed(life, left) - seen[last])
    # Failed, less the time after the test that found it.
    after = every * (np.r_[0.0, np.cumsum(seen)][last]) + seen[last] * (
        left - every * last
    )
    downtime = put @ (_failed_time(life, left) - after)
    events = functools.cache(lambda: rbd.expected_events(end))
    said = "RepairableRBD.expected_events "
    yield Answer(
        said + "system_failures", lambda: events().system_failures, failures
    )
    yield Answer(
        said + "system_downtime", lambda: events().system_downtime, downtime
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(end),
        down,
    )


@drawn(HOW + ", and every combination of the units up and down")
def systems(rng):
    """Two or three such units in a diagram, from new, over one window:
    the system's values, from its units' at every moment of it."""
    shape = rng.choice([name for name in SHAPES if name != "one"])
    names, edges, votes = SHAPES[shape]
    nodes, units = {}, {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        # (The narrower, the longer its waves take to work out.)
        repair, mend = a_repair(rng, mean * 10 ** rng.uniform(-4, 0), 0.25)
        model, life = a_life(rng, mean, mend is not None, least=0.25)
        nodes[name] = {"reliability": model, "repairability": repair}
        units[name] = Repaired(life, mend)
    nodes |= {vote: PerfectReliability for vote in votes}
    rbd = RepairableRBD(edges, nodes, k=votes)
    end = float(1000 * 10 ** rng.uniform(-1.5, 0.5))
    system = System(dict.fromkeys(names), edges, votes)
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
    for result, value in zip(given, by_the_end(system.works, units, end)):
        if np.isfinite(value):  # one it can say
            yield Answer(result, given[result], value)


def by_the_end(works, units, end) -> np.ndarray:
    """What a system of ``Repaired`` ``units``, by name, comes to by the
    ``end``, new at 0: its chance of being down then, the share of the time
    that it has been and its failures. ``works(up)`` says whether it does
    with the units ``up``; not a number where one cannot be said here."""
    names = [*units]

    def chance_down(chances):
        """The system's chance of being down, from each unit's."""
        total = 0.0
        for state in product([True, False], repeat=len(names)):
            if not works({n for n, up in zip(names, state) if up}):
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

    found = np.array(right(False))
    if np.isnan(found).any():
        return found
    return agreed(found, right(True), rtol=1e-4)
