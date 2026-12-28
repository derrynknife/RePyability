"""Units that a repair does not leave as new: by the rule of a process fitted
to their failures (surpyval's recurrent-event models), or by Kijima's models
when a shock may fail them too.

The expected failures are a Poisson process's own, or played a thousand
units at a time by the models' definitions: Lam's geometric process
(Kaminskiy and Krivtsov's G1), and Doyen and Gaudoin's arithmetic reductions
of age and of intensity (Reliability Engineering and System Safety 84,
2004)."""

import functools
import itertools
import math
import os

import numpy as np
import surpyval as surv
from scipy import interpolate, linalg, special, stats
from surpyval import recurrent

from repyability import CCFGroup, Repairable, RepairableRBD, Shocks
from repyability.tests.accuracy.repairable import SHAPES, TAKES
from repyability.tests.accuracy.shared import (
    a_component,
    a_mean,
    a_shape,
    estimated,
)
from repyability.tests.accuracy.standard import (
    Answer,
    drawn,
    problem,
    within,
)

ONE: list = [("s", "a"), ("a", "t")]
SAID = "RepairableRBD."
HOW = "played by the model's own definition; simulated"
PLAYS, RUNS = 40_000, 300


def played(next_failure, until: float) -> np.ndarray:
    """How often each of many units fails by ``until``, each mended in no
    time: ``next_failure(times)`` is when each fails next, given the times of
    all its failures so far (a list of arrays)."""
    times: list = []
    count = np.zeros(PLAYS)
    while True:
        then = next_failure(times)
        count += then < until
        if not (then < until).any():
            return count
        times.append(np.minimum(then, until))


def weibull_left(rng, age, scale, shape):
    """What is left of Weibull lives at each ``age``."""
    past = (np.maximum(age, 0.0) / scale) ** shape
    left = scale * (past + rng.exponential(size=PLAYS)) ** (1 / shape)
    return np.maximum(left - age, 0.0)


def reduced(times, share: float, memory: float, value=lambda t: t):
    """What the repairs so far take off, of the last ``memory`` of them."""
    off, last = 0.0, len(times)
    for j in range(int(min(memory, last))):
        off = off + share * (1 - share) ** j * value(times[last - 1 - j])
    return off


def a_process(rng, kind, scale, shape):
    """A fitted model of a ``kind``, and when its units fail next."""
    share = float(rng.uniform(0.05, 0.95))
    memory = (1, 2, 3, math.inf)[rng.integers(4)]

    def last(times):
        return times[-1] if times else np.zeros(PLAYS)

    if kind == "one renewal":
        # (Of lives ever shorter, infinitely many are over in a time of 1 /
        # 0.15 of the first's.)
        share = float(rng.uniform(-0.15, 0.3))
        model = recurrent.GeneralizedOneRenewal.from_params(
            [scale, shape], share
        )

        def next_failure(times):
            life = scale * rng.weibull(shape, PLAYS)
            return last(times) + life * (1 + share) ** len(times)

    elif kind == "age":
        model = recurrent.ARA.from_params([scale, shape], share, m=memory)

        def next_failure(times):
            now = last(times)
            age = now - reduced(times, share, memory)
            return now + weibull_left(rng, age, scale, shape)

    elif kind == "intensity":
        model = recurrent.ARI.from_params([scale, shape], share, m=memory)

        def rate(t):
            return shape / scale * (t / scale) ** (shape - 1)

        def next_failure(times):
            now = last(times)
            off = reduced(times, share, memory, rate)
            due = rng.exponential(size=PLAYS)

            def gone(t):
                return (
                    (t / scale) ** shape
                    - (now / scale) ** shape
                    - off * (t - now)
                )

            low, high = now, now + scale
            while (gone(high) < due).any():
                high = np.where(gone(high) < due, 2 * high, high)
            for _ in range(50):
                middle = (low + high) / 2
                early = gone(middle) < due
                low = np.where(early, middle, low)
                high = np.where(early, high, middle)
            return high

    else:
        # Kijima's models: what was gained since the last repair, or all of
        # the age, is kept in part.
        q = 1 - share
        model = recurrent.GeneralizedRenewal.from_params(
            [scale, shape], q, kijima="i" if kind == "kijima i" else "ii"
        )

        def next_failure(times):
            ages = np.zeros(PLAYS)
            before = np.zeros(PLAYS)
            for t in times:
                ran = t - before
                if kind == "kijima i":
                    ages = ages + q * ran
                else:
                    ages = q * (ages + ran)
                before = t
            return before + weibull_left(rng, ages, scale, shape)

    return model, next_failure


def failures_seen(rng, rbd, until, right, error, what="cost"):
    """A run in which a failure costs 1, and nothing else anything."""
    run = rbd.cost(
        until,
        mc_samples=RUNS,
        seed=int(rng.integers(2**31)),
        control_variate=False,
    )
    interval = run.mean_interval()
    return Answer(
        SAID + what,
        interval.estimate,
        right,
        standard_error=math.hypot(interval.standard_error, error),
    )


def mean_of(counts):
    return counts.mean(), counts.std(ddof=1) / math.sqrt(len(counts))


#: Those whose repairs take off a part of the age or of the intensity.
RULES = ("age", "intensity")
OTHERS = ("one renewal", "kijima i", "kijima ii")


@drawn(HOW)
def by_a_fitted_process(rng):
    """The failures of a unit mended by a fitted process's own rule, at
    times replaced on dates by a new one."""
    for kind in (*RULES, str(rng.choice(OTHERS))):
        scale = a_mean(rng)
        # (Steep enough for what the repairs take off to show.)
        shape = float(rng.uniform(*((2, 3) if kind in RULES else (0.7, 3))))
        model, next_failure = a_process(rng, kind, scale, shape)
        # From new to a date, or to the end after the last.
        every = float(scale * rng.uniform(1.5, 3))
        dates = int(rng.integers(0, 2))
        rest = float(every * rng.uniform(0.3, 0.9))
        spec = {
            "reliability": model,
            "repairability": "instant",
            "repair_cost": 1.0,
        }
        right, error = mean_of(played(next_failure, rest if dates else every))
        until = every
        if dates:
            whole, more = mean_of(played(next_failure, every))
            right, until = right + dates * whole, dates * every + rest
            error = math.hypot(error, dates * more)
            spec["preventive"] = {
                "policy": "block",
                "interval": every,
                "duration": "instant",
                "cost": 0.0,
            }
        rbd = RepairableRBD(ONE, {"a": spec})
        yield failures_seen(rng, rbd, until, right, error, f"cost {kind}")


@drawn("closed form: a Poisson process's own mean count")
def by_a_poisson_process(rng):
    """The failures of a unit whose repairs leave it as it was, by each
    fitted Poisson process: worked out, and simulated."""
    mean = a_mean(rng)
    shape, slope = float(rng.uniform(0.6, 3)), float(rng.uniform(0.1, 1.5))
    until = float(mean * rng.uniform(0.5, 4))
    x = until / mean
    for model, right in (
        (recurrent.CrowAMSAA.from_params([mean, shape]), x**shape),
        (recurrent.Duane.from_params([shape, mean**-shape]), x**shape),
        (recurrent.HPP.from_params([1 / mean]), x),
        (
            recurrent.CoxLewis.from_params([-math.log(mean), slope / mean]),
            math.expm1(slope * x) / slope,
        ),
    ):
        spec = {
            "reliability": model,
            "repairability": "instant",
            "repair_cost": 1.0,
        }
        rbd = RepairableRBD(ONE, {"a": spec})
        yield Answer(
            SAID + "expected_failures",
            lambda rbd=rbd: rbd.expected_failures(until),
            right,
        )
        yield failures_seen(rng, rbd, until, right, 0.0)


def after_the_last(gone, until: float) -> tuple:
    """Times to ``until``, and the failures expected by each of a unit whose
    next failure goes by when its last was: ``gone(s, t)`` is the hazard it
    has run through from a failure at ``s``, or from new at 0, to ``t``.

    The failures by ``t`` are the first, and the next after each at ``s``: ``M
    = F(0, .) + (the integral of F(s, .) dM(s))``, summed at the middle of
    each step, at two steps that give the answer at none."""

    def summed(steps):
        t = np.linspace(0.0, until, steps + 1)
        middle = (t[1:] + t[:-1]) / 2
        seen = np.zeros(steps + 1)
        for i in range(1, steps + 1):
            by = -np.expm1(-gone(middle[:i], t[i]))
            rest = np.diff(seen[:i]) @ by[:-1] - seen[i - 1] * by[-1]
            seen[i] = (rest - np.expm1(-gone(0.0, t[i]))) / (1 - by[-1])
        return seen

    few, more = summed(1000), summed(2000)[::2]
    return np.linspace(0.0, until, 1001), more + (more - few) / 3


@drawn("the failures' own integral equation, or a closed form")
def overhauled_between_mends(rng):
    """What a unit mended in part costs, overhauled at an age, and the best
    age: by each rule whose next failure goes by when the last was."""
    scale = a_mean(rng)
    shape = float(rng.uniform(1.2, 4))
    share = float(rng.uniform(0.05, 0.95))
    mend = float(10 ** rng.uniform(0, 5))
    overhaul = mend * float(10 ** rng.uniform(0.05, 1.5))
    until = scale * float(rng.uniform(2, 5))

    def hazard(t):
        return (t / scale) ** shape

    def older(s, t):
        # (A share of its age is taken off at each failure.)
        return hazard(t - share * s) - hazard((1 - share) * s)

    def eased(s, t):
        # (A share of the rate it has reached is.)
        rate = shape / scale * (s / scale) ** (shape - 1)
        return hazard(t) - hazard(s) - share * rate * (t - s)

    life = [scale, shape]
    stages, of_each = int(rng.integers(2, 5)), 1 / scale
    grows = float(rng.uniform(0.02, 0.5))
    t = np.linspace(0.0, until, 1001)

    def renewed():
        """The renewals of a life of exponential stages."""
        z = np.exp(2j * np.pi * np.arange(1, stages) / stages)
        early = -np.expm1(-of_each * t[:, None] * (1 - z)) * z / (1 - z)
        return (of_each * t + early.real.sum(axis=1)) / stages

    def slower():
        """The failures of a unit each of whose exponential lives is longer
        than the last by the same share."""
        rates = of_each / (1 + grows) ** np.arange(80)
        moves = np.diag(-rates) + np.diag(rates[:-1], 1)
        step = linalg.expm(moves * t[1])
        chance = np.eye(80)[0]
        seen = [0.0]
        for _ in t[1:]:
            chance = chance @ step
            seen.append(chance @ np.arange(80))
        return np.array(seen)

    kijima = recurrent.GeneralizedRenewal.from_params
    for kind, model, seen in (
        (
            "kijima i",
            kijima(life, 1 - share, kijima="i"),
            lambda: after_the_last(older, until)[1],
        ),
        (
            "age",
            recurrent.ARA.from_params(life, share, m=1),
            lambda: after_the_last(older, until)[1],
        ),
        (
            "intensity",
            recurrent.ARI.from_params(life, share, m=1),
            lambda: after_the_last(eased, until)[1],
        ),
        ("as it was", kijima(life, 1.0, kijima="ii"), lambda: hazard(t)),
        (
            "as new",
            kijima([stages, of_each], 0.0, kijima="ii", dist=surv.Gamma),
            renewed,
        ),
        (
            "slower",
            recurrent.GeneralizedOneRenewal.from_params(
                [of_each], grows, dist=surv.Exponential
            ),
            slower,
        ),
    ):
        unit = Repairable(model)
        unit.set_repair_and_overhaul_costs(cr=mend, co=overhaul)
        costs = mend * seen() + overhaul
        i = int(rng.integers(50, 1001))
        yield Answer(
            f"Repairable.cost {kind}",
            lambda unit=unit, i=i: unit.cost(t[i]),
            costs[i],
        )
        yield Answer(
            f"Repairable.cost_rate {kind}",
            lambda unit=unit, i=i: unit.cost_rate(t[i]),
            costs[i] / t[i],
        )
        rate = interpolate.CubicSpline(t[20:], costs[20:] / t[20:])
        flat = rate.derivative().roots(extrapolate=False)
        if not len(flat) or rate(flat).min() > 0.99 * rate(until):
            # (The best age, if there is one, is past the times followed.)
            continue
        yield Answer(
            f"Repairable.find_optimal_overhaul_interval {kind}",
            lambda unit=unit, rate=rate: float(
                rate(unit.find_optimal_overhaul_interval())
            ),
            rate(flat).min(),
        )
        yield Answer(
            f"Repairable.optimal_overhaul_policy {kind}",
            lambda unit=unit: unit.optimal_overhaul_policy().cost_rate,
            rate(flat).min(),
        )


def times(expected, k):
    """The chance of ``k`` failures where so many are ``expected``."""
    return np.exp(special.xlogy(k, expected) - expected - math.lgamma(k + 1))


class AsItWas:
    """A unit of a ``life`` (SciPy's, from the age at which it ``begins`` to
    fail) whose repairs leave it as it was, each of a time that is a Gamma's
    of ``shape`` and ``rate``: what is expected of it by each time from new,
    as a sum over the age it runs to.

    It fails for the ``k + 1``-th time as it has run for ``a`` at the rate
    ``h(a) exp(-H(a)) H(a)**k / k!``, and ``k`` repairs, a Gamma's of ``k``
    times the shape together, have come before. So of what is left of the time
    ``t`` then, ``x = t - a``, it has failed by ``t`` with the chance that
    ``k`` repairs are over in ``x``, and is down in the repair of it with the
    chance that those are and ``k + 1`` are not. Nothing is taken from 1."""

    def __init__(self, life, begins: float, shape: float, rate: float):
        self.life, self.begins = life, begins
        self.shape, self.rate = shape, rate
        self.known: dict = {}

    def longest(self) -> float:
        """A time by which it has failed some sixty times at the most."""
        return self.begins + self.life.isf(1e-26)

    def fails(self, whole: float, age: np.ndarray):
        """How fast its ``k + 1``-th failure comes at each ``age`` it has run
        to, for each ``k`` that matters by ``whole``."""
        ran = -self.life.logsf(age)
        most = -float(self.life.logsf(whole))
        rate = np.exp(self.life.logpdf(age) + ran)
        for k in range(int(most + 12 * math.sqrt(most) + 25)):
            yield rate * times(ran, k)

    def ages(self, whole: float, ratio: float):
        """The ages up to ``whole`` at the points of a Gauss rule on pieces
        ever shorter towards 0 and towards ``whole``, and the rule's
        weights."""
        x, w = np.polynomial.legendre.leggauss(12)
        # To where next to none of those failed by then have, and to a small
        # part of a repair.
        early = self.life.ppf(1e-10 * self.life.cdf(whole))
        short = min(1e-3 * whole, 1e-2 / self.rate)
        soon, late = (
            whole * ratio ** -np.arange(0.0, math.log(whole / least, ratio))
            for least in (max(early, 1e-60 * whole), short)
        )
        ends = np.unique(np.r_[0.0, soon, whole - late, whole])
        half = np.diff(ends)[:, None] / 2
        return (ends[:-1, None] + half * (1 + x)).ravel(), (half * w).ravel()

    def summed(self, t: float, ratio: float) -> np.ndarray:
        """The chance that it is down at ``t``, its failures and its time
        down by then, and how fast it fails and is back then."""
        whole, out = t - self.begins, np.zeros(5)
        if whole <= 0.0:
            return out
        age, weight = self.ages(whole, ratio)
        left = np.maximum(whole - age, 0.0)
        y = self.rate * left
        out[3] = np.exp(self.life.logpdf(whole))
        # The chance that so many repairs are over in what is left, and by
        # how long they are on average.
        over, spare = np.ones(len(age)), left
        coming = (weight * fails for fails in self.fails(whole, age))
        for k, (chance, then) in enumerate(itertools.pairwise(coming)):
            size = (k + 1) * self.shape
            nexts = special.gammainc(size, y)
            after = left * nexts - size / self.rate * special.gammainc(
                size + 1, y
            )
            on = special.gammaincc(size, y) if k == 0 else over - nexts
            ends = np.exp(
                size * math.log(self.rate)
                + special.xlogy(size - 1, left)
                - y
                - special.gammaln(size)
            )
            out += [
                chance @ on,
                chance @ over,
                chance @ (spare - after),
                # (Those that fail next as their repairs are over.)
                then @ ends,
                chance @ ends,
            ]
            over, spare = nexts, after
        return out

    def by(self, t: float) -> np.ndarray:
        """``summed``, by two rules that agree."""
        if t not in self.known:
            one, other = (self.summed(t, r) for r in (1.6, 1.4))
            assert np.allclose(one, other, rtol=1e-6, atol=1e-18), (one, other)
            self.known[t] = other
        return self.known[t]


def one_left_as_it_was(rng, mean):
    """A unit that a repair leaves as it was: as it is given, and as it is
    followed."""
    kind = str(rng.choice(["Weibull", "LogNormal", "Gamma", "Exponential"]))
    begins = mean * float(rng.uniform(0, 0.5)) if rng.random() < 0.2 else 0.0
    spread, rest = float(rng.uniform(0.15, 2)), mean - begins
    if kind == "Weibull":
        shape = min(max(1 / spread, 0.45), 6.0)
        params = [rest / math.gamma(1 + 1 / shape), shape]
        life = stats.weibull_min(shape, 0, params[0])
    elif kind == "LogNormal":
        params = [math.log(rest) - spread**2 / 2, spread]
        life = stats.lognorm(spread, 0, math.exp(params[0]))
    elif kind == "Gamma":
        params = [spread**-2, spread**-2 / rest]
        life = stats.gamma(params[0], 0, 1 / params[1])
    else:
        params, life = [1 / rest], stats.expon(0, rest)
    takes = mean * within(rng, TAKES)
    stages = float(rng.choice([1.0, 2.0, rng.uniform(1, 12)]))
    offset = {"gamma": begins} if begins else {}
    given = {
        "reliability": getattr(surv, kind).from_params(params, **offset),
        "repairability": surv.Gamma.from_params([stages, stages / takes]),
        "repair": {"model": str(rng.choice(["kijima1", "kijima2"])), "q": 1.0},
    }
    if stages == 1.0:
        given["repairability"] = surv.Exponential.from_params([1 / takes])
    return given, AsItWas(life, begins, stages, stages / takes)


@drawn("a sum over the ages at which each failure comes, by quadrature")
def left_as_it_was_in_some_time(rng):
    """Units whose repairs take time and leave them as they were, alone or
    two together: from the first moments that one may have failed in to many
    lives."""
    yield from mended_in_some_time(rng, one_left_as_it_was)


def mended_in_some_time(rng, one):
    """What is expected over time of units alone or two together, each drawn
    by ``one``: as it is given, and as it is followed."""
    name = str(rng.choice(["one", "one", "series", "parallel"]))
    names, edges, votes = SHAPES[name]
    mean = a_mean(rng)
    parts = {i: one(rng, mean) for i in names}
    rbd = RepairableRBD(edges, {i: given for i, (given, _) in parts.items()})
    units = [unit for _, unit in parts.values()]
    # (To some sixty failures of each at most.)
    last = mean * within(rng, "time, in mean lives")
    last = min([last + 0.01 * mean, *(u.longest() for u in units)])
    first = max(min(u.begins for u in units), 0.0)
    soon = min(u.begins + u.life.ppf(1e-7) for u in units) - first
    soon = min(max(soon, 1e-6 * mean), 0.5 * (last - first))
    if last <= first + soon:
        last = first + 2 * soon
    since = np.geomspace(soon, last - first, 5)
    since[1:-1] *= np.exp(rng.uniform(-0.5, 0.5, 3))
    t = np.sort(first + since)

    def at(time, by=AsItWas.by):
        """The system's, but for its time down: as each unit fails or is back
        with the other up, in series, or down."""
        down, _, _, fails, back = np.transpose([by(u, time) for u in units])
        if name == "one":
            return np.array([down[0], fails[0], back[0]])
        beside = 1 - down[::-1] if name == "series" else down[::-1]
        whole = down.prod()
        if name == "series":
            whole = down.sum() - whole
        return np.array([whole, fails @ beside, back @ beside])

    down, fails, back = np.transpose([at(time) for time in t])
    if name == "one":
        failures, downtime = np.transpose([units[0].by(x)[1:3] for x in t])
    else:
        downtime, failures = over_time(at, t, units, mean).T
    events = functools.cache(lambda: rbd.expected_events(t))
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        down,
    )
    yield Answer(
        SAID + "expected_events system_failures",
        lambda: events().system_failures,
        failures,
    )
    yield Answer(
        SAID + "expected_events system_downtime",
        lambda: events().system_downtime,
        downtime,
        whole=t,
    )
    for i, unit in zip(names, units):
        yield Answer(
            SAID + "expected_events node_failures",
            lambda i=i: events().node_failures[i],
            [unit.by(x)[1] for x in t],
        )
        yield Answer(
            SAID + "expected_events node_downtime",
            lambda i=i: events().node_downtime[i],
            [unit.by(x)[2] for x in t],
            whole=t,
        )
    yield Answer(
        SAID + "mission_unavailability",
        lambda: rbd.mission_unavailability(t),
        downtime / t,
    )
    yield Answer(
        SAID + "availability_rate rate",
        lambda: rbd.availability_rate(t).rate,
        back - fails,
        size=back + fails,
    )


def over_time(at, times, units, mean) -> np.ndarray:
    """The integrals to each of the ``times`` of the first two that ``at``
    gives, by a Gauss rule on pieces ever shorter towards where either unit
    can first fail, and no longer than a part of a life or a few repairs."""
    x, w = np.polynomial.legendre.leggauss(7)
    last = float(times[-1])
    ends = [np.linspace(0, last, int(last / mean) + 2), times]
    for unit in units:
        whole = last - unit.begins
        if whole > 0.0:
            # (To where next to none of those failed by the end have.)
            early = unit.life.ppf(1e-10 * unit.life.cdf(whole))
            halved = math.log2(whole / max(early, 1e-60 * whole))
            ends.append(
                unit.begins + whole * 2.0 ** -np.arange(0, halved, 1.5)
            )
    ends = np.unique(np.concatenate(ends))
    ends = np.append(0.0, ends[(ends > 0) & (ends <= last)])
    half = np.diff(ends)[:, None] / 2
    points = ends[:-1, None] + half * (1 + x)
    by = functools.partial(AsItWas.summed, ratio=2.2)
    values = np.array([at(p, by)[:2] for p in points.ravel().tolist()])
    each = (values.reshape(*points.shape, 2) * (half * w)[..., None]).sum(1)
    total = np.concatenate([np.zeros((1, 2)), np.cumsum(each, axis=0)])
    return total[np.searchsorted(ends, times)]


@drawn(HOW)
def struck_and_mended_in_part(rng):
    """A unit that wears, that shocks fail too, whose repairs take away a
    part of its age whatever failed it."""
    names, edges, votes = a_shape(rng, 2, 2)
    scale, shape = a_mean(rng), float(rng.uniform(1.5, 4))
    kind = str(rng.choice(["kijima1", "kijima2"]))
    q = float(rng.uniform(0.2, 1))
    rate, p = float(rng.uniform(0.5, 4)) / scale, float(rng.uniform(0.3, 1))
    until = float(scale * rng.uniform(1, 4))
    t, age, count = np.zeros((3, PLAYS))
    while (t < until).any():
        left = weibull_left(rng, age, scale, shape)
        ran = np.minimum(left, rng.exponential(1 / (rate * p), PLAYS))
        t = t + ran
        count += t < until
        age = age + q * ran if kind == "kijima1" else q * (age + ran)
    unit = {
        "reliability": surv.Weibull.from_params([scale, shape]),
        "repairability": "instant",
        "repair_cost": 1.0,
        "repair": {"model": kind, "q": q},
    }
    rbd = RepairableRBD(
        edges,
        {"a": unit, "b": a_component(1 / scale, 20 / scale)},
        ccf_groups=[CCFGroup(["a", "b"], Shocks(rate, p))],
    )
    yield failures_seen(rng, rbd, until, *mean_of(count))


@problem("closed form: the balance of two pumps, over a window from new")
def a_run_on_two_processors():
    """Two alike pumps, either of them enough, simulated in two processes."""
    if (os.cpu_count() or 1) < 2:
        return
    fails, mended, until = 1 / 100, 1 / 60, 400.0
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        dict.fromkeys("ab", a_component(fails, mended)),
    )
    run = rbd.availability(
        until, mc_samples=3_000, seed=5, n_jobs=2, control_variate=False
    )
    both = fails + mended
    q, x = fails / both, both * until
    down = 1 + 2 * math.expm1(-x) / x - math.expm1(-2 * x) / (2 * x)
    yield estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        1 - q**2 * down,
    )
