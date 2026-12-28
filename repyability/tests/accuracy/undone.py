"""Units whose repairs undo a part of their wear (Kijima's models, ``q``
below 1), followed one failure after another.

Under Kijima I a unit that failed last once it had run ``s`` is of age ``q s +
u - s`` once it has run ``u``; under Kijima II one that failed at the age ``e``
is put back to ``q e``. Its next failure's density follows from the last's by
one integral, taken by the trapezoidal rule on points even in the log of the
time or of the age (over which a wearing part's density is smooth), at two
steps whose errors go with the square of the step."""

import math

import numpy as np
import surpyval as surv
from scipy import interpolate, optimize, special, stats

from repyability import RepairableRBD
from repyability.tests.accuracy.mended import (
    ONE,
    SAID,
    TAKES,
    AsItWas,
    mended_in_some_time,
)
from repyability.tests.accuracy.shared import a_mean
from repyability.tests.accuracy.standard import Answer, drawn, within

#: The most failures a unit is followed for.
MOST = 40


def closer(few, more):
    """What values at a step and at half of it, the error going with its
    square, are at none."""
    return more + (more - few) / 3


class Failures:
    """How fast each of ``most`` failures of a unit mended by Kijima I comes,
    to a time ``until``: at points even in ``v = log t + w t / until``, close
    in the log of the time while it is short and in the time after."""

    def __init__(self, life, q: float, until: float, most: int):
        early = life.ppf(1e-7)
        self.weight = math.log(until / early) / until
        ends = self.place(np.array([early, until]))
        steps, few = 500, None
        while True:
            v, step = np.linspace(*ends, steps + 1, retstep=True)
            more = self.followed(life, q, most, v, step)
            if few is not None:
                off = abs(few - more[:, ::2]).max()
                if off < 0.01 * more.max():
                    break
                assert steps < 4000, "the steps do not settle"
            steps, few = 2 * steps, more
        #: The points, their times, and how fast each failure comes at each,
        #: by ``v``. (The first is known; the rest are smooth.)
        self.v = v[::2]
        self.t = self.time(self.v)
        self.comes = np.maximum(closer(few, more[:, ::2]), 0.0)

    def place(self, t):
        return np.log(t) + self.weight * t

    def time(self, v):
        x = special.wrightomega(v + math.log(self.weight))
        return x / self.weight

    def followed(self, life, q, most, v, step):
        s = self.time(v)
        slope = s / (1 + self.weight * s)
        with np.errstate(over="ignore", invalid="ignore"):
            density = np.exp(
                life.logpdf(np.maximum(s[:, None] - (1 - q) * s, 0.0))
                - life.logsf(q * s)
            )
        moves = np.tril(density) * slope[:, None] * step
        moves[np.diag_indices(len(v))] /= 2
        out = [life.pdf(s) * slope]
        while len(out) < most:
            out.append(moves @ out[-1])
        return np.array(out)


class UndoneInPart(AsItWas):
    """A unit of a ``life`` whose repairs undo ``1 - q`` of what it has aged
    since the last, each of a time that is a Gamma's: followed as one that
    they leave as it was, but for how fast each failure comes."""

    def __init__(self, life, q: float, shape: float, rate: float):
        super().__init__(life, 0.0, shape, rate)
        self.q = q

        def seen(t):
            # (About how often it has failed: as it ages, and as if new.)
            aged = -self.life.logsf(q * t) / q
            return aged + t / self.life.mean() - MOST / 2

        self.until = optimize.brentq(seen, 0.0, MOST * self.life.mean())
        self.comes = None

    def longest(self) -> float:
        return self.until

    def fails(self, whole, age):
        if self.comes is None:
            self.failures = Failures(self.life, self.q, self.until, 3 * MOST)
            v, out = self.failures.v, self.failures.comes
            # (No more than are ever seen.)
            seen = np.trapezoid(out, v, axis=1) > 1e-16
            self.comes = interpolate.CubicSpline(v, out[seen].T)
        v = self.failures.place(age)
        out = np.where((v < self.comes.x[0])[:, None], 0.0, self.comes(v))
        slope = 1 / age + self.failures.weight
        yield self.life.pdf(age)
        yield from np.maximum(out[:, 1:] * slope[:, None], 0.0).T
        yield np.zeros(len(age))


def a_wearing_life(rng, mean):
    """A life, as SciPy's and as SurPyval's."""
    kind = str(rng.choice(["Weibull", "LogNormal", "Gamma"]))
    spread = float(rng.uniform(0.15, 1.5))
    if kind == "Weibull":
        shape = min(max(1 / spread, 0.6), 6.0)
        params = [mean / math.gamma(1 + 1 / shape), shape]
        life = stats.weibull_min(shape, 0, params[0])
    elif kind == "LogNormal":
        params = [math.log(mean) - spread**2 / 2, spread]
        life = stats.lognorm(spread, 0, math.exp(params[0]))
    else:
        params = [spread**-2, spread**-2 / mean]
        life = stats.gamma(params[0], 0, 1 / params[1])
    return life, getattr(surv, kind).from_params(params)


def one_undone_in_part(rng, mean):
    """A unit mended by Kijima I: as it is given, and as it is followed."""
    life, model = a_wearing_life(rng, mean)
    q = float(rng.uniform(0.05, 0.95))
    takes = mean * within(rng, TAKES)
    stages = float(rng.choice([1.0, 2.0, rng.uniform(1, 12)]))
    given = {
        "reliability": model,
        "repairability": surv.Gamma.from_params([stages, stages / takes]),
        "repair": {"model": "kijima1", "q": q},
    }
    return given, UndoneInPart(life, q, stages, stages / takes)


@drawn("each failure's density from the last's, by quadrature")
def undone_in_part(rng):
    """Units whose repairs take time and undo a part of what they have aged
    since the last (Kijima I), alone or two together, over time."""
    yield from mended_in_some_time(rng, one_undone_in_part)


def ages(life, q: float, most: int, m: int):
    """The mean age at each of ``most`` failures of a unit mended by Kijima
    II, and in the long run; ``m`` steps are a repair's share of an age."""
    low = math.log(life.ppf(1e-13))

    def followed(m, least):
        step = -math.log(q) / m
        high = math.log(life.isf(least))
        v = low + step * np.arange(int((high - low) / step) + 2)
        y = np.exp(v)
        with np.errstate(over="ignore", invalid="ignore"):
            density = np.exp(life.logpdf(y)[:, None] - life.logsf(q * y))
        moves = np.nan_to_num(density) * y[:, None] * step
        behind = np.subtract.outer(np.arange(len(v)), np.arange(len(v)))
        moves[behind < -m] = 0.0
        moves[behind == -m] /= 2
        out = [life.pdf(y) * y]
        while len(out) < most:
            out.append(moves @ out[-1])
        # What a failure leaves as it is, of a chance of 1 in all.
        still = np.eye(len(v)) - moves + step * out[0][:, None]
        out.append(np.linalg.solve(still, out[0]))
        return np.array(out) * y * step

    # (As far as next to none are older: it may age far past a new unit's
    # life where its hazard falls.)
    least = 1e-13
    while True:
        few = followed(m, least)
        if few[-1, -1] < 1e-10 * few[-1].sum():
            break
        least **= 1.5
    return closer(few.sum(axis=1), followed(2 * m, least).sum(axis=1))


@drawn("each failure's density from the last's, by quadrature")
def undone_in_part_for_good(rng):
    """What a unit whose repairs undo a part of its wear is worth in the long
    run: by Kijima I, replaced at one of its failures, at an age, or at
    whichever comes first; by Kijima II, replaced at a failure or never."""
    mean = a_mean(rng)
    life, model = a_wearing_life(rng, mean)
    q = float(rng.uniform(0.05, 0.95))
    takes, change = (mean * within(rng, TAKES) for _ in range(2))
    mend, new, early = 10 ** rng.uniform(0, 3, 3)
    down = float(10 ** rng.uniform(-2, 1))
    limit = int(rng.integers(2, 9))
    age = mean * float(rng.uniform(0.3, 6))

    # A cycle's time up, its failures, and the chances that it ends with one
    # or at the age.
    known = Failures(life, q, age, 3 * MOST)
    rises = interpolate.CubicSpline(known.v, known.comes, axis=1)
    runs = interpolate.CubicSpline(known.v, known.comes * known.t, axis=1)
    last, ran = (r.integrate(*known.v[[0, -1]]) for r in (rises, runs))
    last[0] = life.cdf(age)
    kinds = {
        "kijima1 age": (age, last.sum(), 0.0, 1.0),
        "kijima1 first": (
            ran[limit - 1] + age * (1 - last[limit - 1]),
            last[:limit].sum(),
            last[limit - 1],
            1 - last[limit - 1],
        ),
    }
    m = max(2, math.ceil(-math.log(q) / 0.02))
    means = ages(life, q, limit, m)
    kinds["kijima2 never"] = ((1 - q) * means[-1], 1.0, 0.0, 0.0)
    kinds["kijima2 failure"] = (
        means[limit - 1] + (1 - q) * means[: limit - 1].sum(),
        limit,
        1.0,
        0.0,
    )
    for kind, (up, fails, at_failure, at_age) in kinds.items():
        rule, ends = kind.split()
        spec = {
            "reliability": model,
            "repairability": surv.Exponential.from_params([1 / takes]),
            "repair": {"model": rule, "q": q},
            "repair_cost": mend,
            "replace_cost": new,
        }
        if ends in ("first", "failure"):
            spec["replace_after"] = limit
        if ends in ("age", "first"):
            spec["preventive"] = {
                "interval": age,
                "duration": surv.Exponential.from_params([1 / change]),
                "cost": early,
            }
        rbd = RepairableRBD(ONE, {"a": spec}, downtime_cost_rate=down)
        off = fails * takes + at_age * change
        cycle = up + off
        spent = fails * mend + at_failure * new + at_age * early + down * off
        for what, right in (
            ("mean_unavailability", off / cycle),
            ("system_failure_frequency", fails / cycle),
            ("expected_cost_rate", spent / cycle),
        ):
            yield Answer(
                f"{SAID}{what} {kind}",
                getattr(rbd, what),
                right,
            )
