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
from repyability.tests.accuracy.repairable import SHAPES, TAKES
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


def a_life(rng, mean, at_once=True, never=True, least=0.1):
    """A life with, at times, a share dead on arrival, one never failing or
    an offset, or several of these: the surpyval model and its ``Shape``."""
    kind, params, law = a_shape(rng, mean, least=least)
    given, shares = {}, some_shares(rng)
    if not at_once:
        shares.pop("at_once", None)
    if not never:
        shares.pop("never", None)
    if shares.get("at_once"):
        given["f0"] = shares["at_once"]
    if shares.get("never"):
        given["lfp_p"] = 1 - shares["never"]
    if rng.random() < 0.15:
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
    repair, mend = a_repair(rng, mean * within(rng, TAKES))
    age = float(mean * rng.uniform(0.1, 1.5)) if rng.random() < 0.4 else 0.0
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": model, "repairability": repair}},
    )
    t = np.sort(mean * 10 ** rng.uniform(-4, 2, 6))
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
            whole=t,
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
    and its repair, from when a failure is next to impossible on, at times
    and over the time to one of them."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    models, shapes = {}, {}
    for role, drawn_one in {
        "reliability": a_life(rng, mean, least=0.25),
        "repairability": a_repair(rng, mean * within(rng, TAKES), 0.25),
    }.items():
        models[role], shapes[role] = drawn_one
    if not shapes["repairability"]:
        return
    age = float(mean * rng.uniform(0.1, 1.5)) if rng.random() < 0.3 else 0.0
    t = np.sort(mean * 10 ** rng.uniform(-3, 2, 3))

    def down(shapes, other=False):
        """At the times, and up to each as a share of it."""
        found = Repaired(*shapes.values(), age).values(t, other)
        return np.array([found[0], found[3] / t])

    asked, sizes, right = [], [], []
    for role, model in models.items():
        for name, (size, moved) in numbers_of(model, shapes[role]).items():
            asked.append(f"{role}.{name}")
            sizes.append(size)
            # By the differences of four points, in proportion.
            ways = [
                sum(
                    share * down({**shapes, role: moved(by * STEP)}, other)
                    for by, share in ((1, 8), (-1, -8), (2, -1), (-2, 1))
                )
                / (12 * STEP)
                for other in (False, True)
            ]
            right.append(agreed(*ways, rtol=1e-4))
    now, right_ = down(shapes), np.array(right)
    keep = np.isfinite(right_).all(axis=0)  # those it can say
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": models})
    state = {"a": NodeState(age=age)} if age else None
    until = int(rng.integers(len(t)))

    def given(**when):
        found = rbd.parameter_sensitivity(state=state, **when)["a"]
        return np.array([-size * found[n] for n, size in zip(asked, sizes)])

    for said, some, when in (
        ("", keep[0], {"x": t[keep[0]]}),
        (
            " window",
            keep[1] & (np.arange(len(t)) == until),
            {"window": t[until]},
        ),
    ):
        if some.any():
            i = int("window" in when)
            slopes = right_[:, i, some]
            yield Answer(
                "RepairableRBD.parameter_sensitivity any life" + said,
                lambda when=when, some=some: given(**when).reshape(
                    -1, some.sum()
                ),
                slopes,
                size=slopes_beside(slopes, now[i, some]),
            )


def integrals(values, edges, rtol=1e-4, most=math.inf):
    """The integral of each row of ``values(t)`` from the first of
    ``edges`` to the last: by Gauss's rule of 8 points on the pieces
    between them, each halved until its values are a polynomial that the
    rule integrates exactly, to ``rtol`` of the whole; not a number where
    that takes more than ``most`` of them."""
    x, w = np.polynomial.legendre.leggauss(8)
    last = np.polynomial.legendre.legvander(x, 7)[:, 6:] * w[:, None] * 7.5
    pieces, done, taken = np.column_stack([edges[:-1], edges[1:]]), 0.0, 0
    while len(pieces):
        taken += len(pieces)
        if taken > most:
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
    end = float(life.mean * 10 ** rng.uniform(-1.5, 2))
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
        said + "system_downtime",
        lambda: events().system_downtime,
        downtime,
        whole=end,
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(end),
        down,
    )


def after_tests(law, tests, y) -> np.ndarray:
    """The chances that a time of ``law`` and then one of ``tests`` (each a
    law of scipy's) are over by ``y``, and how fast that rises then: Gauss's
    rule on pieces that close in on where the first of them has just
    started, and end at the second's quantiles."""
    ends = tests.ppf(
        [1e-12, 1e-6, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1 - 1e-9]
    )
    left = np.r_[0.0, y * 0.5 ** np.arange(150.0), y - ends]
    left = np.unique(left[(left >= 0) & (left <= y)])
    points, weights = np.polynomial.legendre.leggauss(16)
    half = np.diff(left)[:, None] / 2
    at = left[:-1, None] + half * (1 + points)
    dense = half * weights * tests.pdf(y - at)
    return np.array([np.sum(dense * law.cdf(at)), np.sum(dense * law.pdf(at))])


@drawn("a life and the tests gone through, as one integral")
def tested_as_a_guarantee_ends(rng):
    """A unit new or of an age, tested for times that vary, soon after the
    life it is guaranteed may end: it is in service so long only once the
    tests before, which it does not age in, are over."""
    mean, every = 1000.0, float(1000 * 10 ** rng.uniform(-1.5, 0.3))
    kind, params, law = a_shape(rng, mean)
    before = int(np.ceil(10 ** rng.uniform(0, 1.7)))
    k = int(rng.integers(1, 10))
    takes = every * 10 ** rng.uniform(-3.5, -1.6)
    sure = every * (before + float(rng.uniform(0.02, 0.9)))
    age = float(rng.uniform(0, sure)) if rng.random() < 0.3 else 0.0
    rbd = RepairableRBD(
        SHAPES["one"][1],
        {
            "a": {
                "reliability": kind.from_params(params, gamma=sure + age),
                "repairability": surv.Exponential.from_params([1 / 20]),
                "inspection": {
                    "interval": every,
                    "duration": surv.Gamma.from_params([k, k / takes]),
                },
            }
        },
    )
    now = NodeState(age=age, since_scheduled=0.0)
    state = {"a": now} if age else None
    soon = (every * (before + 1) - sure) * 10 ** rng.uniform(-3, 0, 4)
    tests = stats.gamma(k * before, scale=takes / k)
    failed, rate = np.transpose([after_tests(law, tests, y) for y in soon])
    times = sure + soon
    last = stats.gamma(k, scale=takes / k).sf(times - every * before)
    said = "RepairableRBD."
    yield Answer(
        said + "point_unavailability",
        lambda: rbd.point_unavailability(times, state=state),
        failed + last,
    )
    yield Answer(
        said + "expected_events node_failures",
        lambda: rbd.expected_events(times, state=state).node_failures["a"],
        failed,
    )
    yield Answer(
        said + "failure_frequency",
        lambda: rbd.failure_frequency(times, state=state) * mean,
        rate * mean,
    )


def _chance_down(works, names, chances):
    """The chance that a system which ``works`` with some of its units up is
    down, from each unit's."""
    total = 0.0
    for state in product([True, False], repeat=len(names)):
        if not works({n for n, up in zip(names, state) if up}):
            total = total + math.prod(
                1 - chances[n] if up else chances[n]
                for n, up in zip(names, state)
            )
    return total


class _Tested:
    """A unit of ``life`` tested at ``tests`` (rising, the first after 0),
    in service at 0 at ``age``, last known to work ``known`` before 0, and
    renewed in no time by the test that finds it failed."""

    def __init__(self, life, tests, age=0.0, known=0.0):
        self.life, self.age, self.known = life, age, known
        self.times = np.r_[0.0, tests]
        # The chance that each test puts in a new unit: one put in before
        # it, failed since the test before.
        self.put = np.r_[1.0, np.zeros(len(tests))]
        for j in range(1, len(self.times)):
            by = self._failed(j, self.times[j])
            by[:-1] -= self._failed(j - 1, self.times[j - 1])
            self.put[j] = self.put[:j] @ by

    def _failed(self, j, t):
        """The chance that the unit put in at each test before the ``j``-th
        has failed by ``t``."""
        by = _failed(self.life, t - self.times[:j])
        if j and self.age:
            before, now = _failed(self.life, self.age + np.r_[-self.known, t])
            if self.known == self.age:
                before = 0.0  # (Put in since its last test, perhaps dead.)
            by[0] = (now - before) / (1 - before)
        return by

    def down(self, t, before=False):
        """Its chance of being down at ``t``, or just before it."""
        side = "left" if before else "right"
        j = max(int(np.searchsorted(self.times, t, side=side)), 1)
        by = self._failed(j, t)
        by[:-1] -= self._failed(j - 1, self.times[j - 1])
        return self.put[:j] @ by


@drawn(
    "sums over the tests, one of which puts in each new unit, and every "
    "combination of the units up and down"
)
def tested_systems(rng):
    """Two or three units of lives that spread widely, whose rate of failing
    may have no bound as they are put in, tested at the same times or in
    turn: over a window from new or from an age, and in the long run."""
    shape = rng.choice([name for name in SHAPES if name != "one"])
    names, edges, votes = SHAPES[shape]
    system = System(dict.fromkeys(names), edges, votes)
    chance_down = functools.partial(_chance_down, system.works, names)
    every = float(1000 * 10 ** rng.uniform(-2, 1))
    in_turn = rng.random() < 0.5
    end = float(every * rng.uniform(0.2, 12))
    nodes, lives, units, state, first = {}, {}, {}, {}, {}
    for i, name in enumerate(names):
        # (Units dead on arrival at one test are counted in an order.)
        model, life = a_life(
            rng,
            1000 * np.exp(rng.uniform(-1, 1)),
            at_once=in_turn,
            never=False,
            least=float(3 ** rng.random()),
        )
        first[name] = every * (i / len(names) if in_turn and i else 1.0)
        test = {"interval": every}
        if in_turn and i:
            test["offset"] = first[name]
        nodes[name] = {
            "reliability": model,
            "repairability": "instant",
            "inspection": test,
        }
        lives[name] = life
    aged = rng.random() < 0.4
    for name, life in lives.items():
        age = float(1000 * rng.uniform(0.1, 1.5)) if aged else 0.0
        since = every - first[name]
        state[name] = NodeState(age=age, since_scheduled=since)
        tests = np.arange(first[name], end, every)
        units[name] = _Tested(life, tests, age, min(age, since))
    nodes |= {vote: PerfectReliability for vote in votes}
    rbd = RepairableRBD(edges, nodes, k=votes)

    # Between tests the system only fails; and a unit put in at a test (or
    # new at 0) may be dead on arrival.
    stops = np.unique(np.concatenate([u.times for u in units.values()]))
    failures = 0.0
    for a, b in zip(stops, np.r_[stops[1:], end]):
        at = {n: u.down(a) for n, u in units.items()}
        failures += chance_down(
            {n: u.down(b, before=True) for n, u in units.items()}
        ) - (chance_down(at) if a or aged else 0.0)
        for name, unit in units.items():
            if a and a in unit.times:
                put = unit.put[np.searchsorted(unit.times, a)]
                failures += (put * lives[name].at_once) * (
                    chance_down({**at, name: 1.0})
                    - chance_down({**at, name: 0.0})
                )

    def values(t):
        return np.array(
            [
                [
                    chance_down({n: u.down(x) for n, u in units.items()})
                    for x in t
                ]
            ]
        )

    begins = [
        a + life.offset
        for n, life in lives.items()
        for a in units[n].times
        if a + life.offset < end
    ]
    pieces = np.unique(np.r_[stops, begins, end])
    given = {"state": state} if aged else {}
    events = functools.cache(lambda: rbd.expected_events(end, **given))
    said = "RepairableRBD.expected_events "
    yield Answer(
        said + "system_failures", lambda: events().system_failures, failures
    )
    yield Answer(
        said + "system_downtime",
        lambda: events().system_downtime,
        integrals(values, pieces)[0],
        whole=end,
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(end, **given),
        values([end])[0, 0],
    )

    # The long run: one test in so many puts in a new unit, whatever came
    # before.
    settled = {}
    for name, life in lives.items():
        tests, size = np.arange(1.0), 1000
        while _failed(life, every * tests[-1]) < 1 - 1e-9 and size < 10**7:
            tests, size = np.arange(float(size)), 2 * size
        settled[name] = life, every * tests

    def long_run(name, since):
        """Its chance of being down so long after a test."""
        life, tests = settled[name]
        by = _failed(life, tests)
        now = _failed(life, tests + since)
        rise = (now - np.r_[0.0, by[1:]]).sum()
        return rise / (1 + (1 - by[1:]).sum())

    failures = 0.0
    stops = np.unique([first[n] % every for n in names])
    for a, b in zip(stops, np.r_[stops[1:], every]):
        since = {n: (a - first[n]) % every for n in names}
        at = {n: long_run(n, since[n]) for n in names}
        failures += chance_down(
            {n: long_run(n, since[n] + b - a) for n in names}
        ) - chance_down(at)
        for name in names:
            if first[name] % every == a:
                failures += at[name] * (
                    chance_down({**at, name: 1.0})
                    - chance_down({**at, name: 0.0})
                )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        failures / every,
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
        repair, mend = a_repair(rng, mean * within(rng, TAKES))
        model, life = a_life(rng, mean, mend is not None)
        nodes[name] = {"reliability": model, "repairability": repair}
        units[name] = Repaired(life, mend)
    nodes |= {vote: PerfectReliability for vote in votes}
    rbd = RepairableRBD(edges, nodes, k=votes)
    end = float(1000 * 10 ** rng.uniform(-1.5, 2))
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

    chance_down = functools.partial(_chance_down, works, names)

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

    def right(other, over=True):
        totals = np.full(2, np.nan)
        if over:
            totals = integrals(
                functools.partial(values, other=other), pieces, most=40
            )
        now = values(np.array([end]), other)[0, 0]
        # (Those dead on arrival fail at 0, all at once.)
        return np.array([now, totals[0] / end, dead + totals[1]])

    found = right(False)
    return agreed(found, right(True, np.isfinite(found).all()), rtol=1e-4)
