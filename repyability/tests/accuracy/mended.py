"""Units that a repair does not leave as new: by the rule of a process fitted
to their failures (surpyval's recurrent-event models), or by Kijima's models
when a shock may fail them too.

The expected failures are a Poisson process's own, or played a thousand
units at a time by the models' definitions: Lam's geometric process
(Kaminskiy and Krivtsov's G1), and Doyen and Gaudoin's arithmetic reductions
of age and of intensity (Reliability Engineering and System Safety 84,
2004)."""

import math
import os

import numpy as np
import surpyval as surv
from surpyval import recurrent

from repyability import CCFGroup, RepairableRBD, Shocks
from repyability.tests.accuracy.shared import (
    a_component,
    a_mean,
    a_shape,
    estimated,
)
from repyability.tests.accuracy.standard import Answer, drawn, problem

ONE: list = [("s", "a"), ("a", "t")]
SAID = "RepairableRBD."
HOW = "played by the model's own definition; simulated"
PLAYS, RUNS = 40_000, 2_000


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
