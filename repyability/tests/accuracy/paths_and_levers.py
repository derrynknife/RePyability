"""Units run under covariates that change on the diagram's clock, lives read
off records of every kind, and systems with their numbers moved."""

import dataclasses
import functools
import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import surpyval as surv
from surpyval.univariate.regression import CovariatePath

from repyability import (
    FaultTree,
    NodeState,
    NonRepairable,
    PhasedMission,
    RepairableRBD,
)
from repyability.tests.accuracy import diagrams, networks
from repyability.tests.accuracy.lives import halved, summed
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.unrepaired import (
    Life,
    System,
    a_diagram,
    drawn_times,
)

# Units whose covariates change with the diagram's time.


@functools.cache
def fitted(family: str):
    """A Weibull regression on one covariate, for its numbers to be set."""
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 1, 60)
    x = rng.weibull(2.0, 60) * np.exp(-0.4 * z)
    return getattr(surv, "Weibull" + family).fit(x, Z=z[:, None])


@dataclass(frozen=True)
class OnAPath:
    """A Weibull life whose covariate ``z`` at the diagram's time is a line
    between ``values`` at ``times`` (``steps``: each held to the next), flat
    past them, or all of it again every ``period``. The covariate multiplies
    the hazard by ``exp(effect z)`` (``PH``), adds ``effect z`` to it
    (``AH``), or runs the clock that many times as fast (``AFT``)."""

    family: str
    scale: float
    shape: float
    effect: float
    times: np.ndarray
    values: np.ndarray
    steps: bool
    period: float = math.inf

    def at(self, t):
        """The covariate at ``t``."""
        t = np.mod(t, self.period)
        if not self.steps:
            return np.interp(t, self.times, self.values)
        place = np.searchsorted(self.times, t, "right") - 1
        return self.values[np.maximum(place, 0)]

    def bends(self, until: float):
        """When the path turns, or jumps, by ``until``."""
        bends = self.times
        if self.period < math.inf:
            starts = np.arange(0, until, self.period)
            bends = np.add.outer(starts, bends).ravel()
        return bends[bends <= until]

    def used(self, put_in, age: float, ends):
        """The cumulative hazard that a unit put in at each of ``put_in``
        (a row each), at ``age``, gathers by each of ``ends`` (a column
        each; those before it nothing), summed by Gauss's rule over the
        pieces between the ends and the path's bends."""
        marks = np.unique(np.r_[ends, self.bends(ends[-1])])
        x, w = np.polynomial.legendre.leggauss(6)
        low = np.maximum(marks[:-1], put_in[:, None])
        wide = np.maximum(marks[1:], put_in[:, None]) - low
        t = low[:, :, None] + wide[:, :, None] * (1 + x) / 2
        old = age + t - put_in[:, None, None]
        z = self.effect * self.at(t)
        if self.family == "AFT":
            rate = np.exp(z)
        elif self.family == "PH":
            with np.errstate(divide="ignore"):
                rate = np.exp(z) * old ** (self.shape - 1)
            rate = rate * self.shape / self.scale**self.shape
        else:
            rate = old ** (self.shape - 1) * self.shape
            rate = rate / self.scale**self.shape + z
        gone = np.cumsum((rate @ w) / 2 * wide, axis=1)
        found = np.c_[np.zeros(len(put_in)), gone]
        found = found[:, np.searchsorted(marks, ends)]
        return (
            found
            if self.family != "AFT"
            else (found / self.scale) ** (self.shape)
        )

    def followed(self, until: float, mended: float, age: float, n: int):
        """The failures expected by ``until`` and the chance of being down
        then, of a unit replaced in an exponential time of the mean
        ``mended``: in ``n`` steps or a few more, none across a bend of the
        path, those put in within a step at its middle, and evenly through
        it."""
        marks = np.unique(np.r_[0.0, self.bends(until), until])
        each = np.ceil(np.diff(marks) / until * n).astype(int)
        at = np.concatenate(
            [
                np.linspace(a, b, k, endpoint=False)
                for a, b, k in zip(marks[:-1], marks[1:], each)
            ]
        )
        at = np.r_[at, until]
        n, steps = len(at) - 1, np.diff(at)
        middle = (at[1:] + at[:-1]) / 2
        first = -np.expm1(-self.used(np.array([0.0]), age, at)[0])
        over = -np.expm1(-self.used(middle, 0.0, at))
        stays = np.exp(-steps / mended)
        # Still down of a step's failures.
        shares = -np.expm1(-steps / mended) * mended / steps
        put_in, down, before = np.zeros(n), 0.0, 0.0
        for i in range(1, n + 1):
            stay, share = stays[i - 1], shares[i - 1]
            known = first[i] + over[: i - 1, i] @ put_in[: i - 1]
            # failed = known + own (down (1 - stay) + (1 - share) fails)
            own = over[i - 1, i]
            total = known + own * (down * (1 - stay) - (1 - share) * before)
            failed = total / (1 - own * (1 - share))
            fails = failed - before
            put_in[i - 1] = down * (1 - stay) + (1 - share) * fails
            down, before = down * stay + share * fails, failed
        return np.array([before, down])


@drawn("each unit's hazard gathered along the path, in ever finer steps")
def under_changing_covariates(rng):
    """A unit whose load steps, or rises and falls (at once at one time),
    with the diagram's time, once or over and over, given by its points or as
    a function of time, each of its failures replaced: how often it fails
    over a window, and whether it is down at the end."""
    scale = float(1000 * 10 ** rng.uniform(-1, 1))
    family = str(rng.choice(["PH", "AH", "AFT"]))
    shape = float(rng.uniform(1.0, 5))
    effect = float(rng.uniform(0.2, 1.5))
    until = scale * float(10 ** rng.uniform(-0.3, 0.3))
    steps = bool(rng.random() < 0.3)
    count = int(rng.integers(2, 6))
    times = np.r_[0.0, np.sort(rng.uniform(0.05, 1, count - 1)) * until]
    values = rng.uniform(0, 1.5, count)
    if not steps:  # at once, or all but
        jump = int(rng.integers(count))
        after = times[jump] + float(rng.choice([0, 1e-7])) * until
        times = np.insert(times, jump + 1, after)
        values = np.insert(values, jump + 1, rng.uniform(0, 1.5))
    again = not steps and rng.random() < 0.4
    period = times[-1] * float(rng.uniform(1.05, 1.5)) if again else math.inf
    given = effect / scale if family == "AH" else effect
    life = OnAPath(family, scale, shape, given, times, values, steps, period)
    mended = scale * float(10 ** rng.uniform(-3, -0.5))
    # (An age has no meaning on a clock whose speed changes.)
    aged = family != "AFT" and rng.random() < 0.5
    age = scale * float(rng.uniform(0.1, 1)) if aged else 0.0
    model = fitted(family).with_params([scale, shape, given])
    if steps:
        path: Any = surv.StepSchedule.from_changepoints(times, values[:, None])
    elif rng.random() < 0.5:
        path = CovariatePath.from_points(
            times, values[:, None], period=period if again else None
        )
    else:
        path = CovariatePath.from_callable(
            lambda t: np.interp(t, times, values),
            breakpoints=times,
            period=period if again else None,
        )
    # (To 1e-5 where it is small: 150 runs show no less than 1/150.)
    failures, down = halved(
        lambda n: life.followed(until, mended, age, n), 32, 1e-3, 7, 0.01
    )
    size = 150

    @functools.cache
    def runs():
        rbd = RepairableRBD(
            [("s", "a"), ("a", "t")],
            {
                "a": {
                    "reliability": model,
                    "repairability": surv.Exponential.from_params(
                        [1 / mended]
                    ),
                    "covariates": path,
                }
            },
        )
        return rbd.simulate_timelines(
            until,
            mc_samples=size,
            seed=1,
            state={"a": NodeState(age=age)} if age else None,
        ).components["a"]

    @functools.cache
    def counts():
        """The failures of each run: every other change of state."""
        return np.array([(len(run.changes) + 1) // 2 for run in runs()])

    said = "RepairableRBD.simulate_timelines "
    kind = f", {family} on a path"
    yield Answer(
        said + "failures" + kind,
        lambda: counts().mean(),
        failures,
        standard_error=lambda _: max(
            counts().std() / math.sqrt(size), math.sqrt(failures) / size
        ),
    )
    yield Answer(
        said + "down at the end" + kind,
        lambda: np.mean([len(run.changes) % 2 for run in runs()]),
        down,
        standard_error=max(math.sqrt(down * (1 - down) / size), 1 / size),
    )


# Lives read off records.


@drawn("the estimate's formula, and sums over the lines between its points")
def off_records_of_every_kind(rng):
    """What replacing a part at an age costs, its life read off records with
    units still running or failing at one time, by each of the estimators."""
    count = int(rng.integers(6, 60))
    x = 1000 * rng.weibull(float(rng.uniform(1.2, 6)), count)
    if rng.random() < 0.4:  # read to the nearest 50 h: some fail together
        x = np.maximum(np.round(x / 50), 1) * 50
    running = rng.random(count) < rng.choice([0.0, 0.3, 0.6])
    running[int(rng.integers(count))] = False
    kind = str(rng.choice(["KaplanMeier", "NelsonAalen", "FlemingHarrington"]))
    ages, left, used = np.unique(x), 1.0, 0.0
    lasting = [1.0]
    for t in ages:
        at_risk = int(np.sum(x >= t))
        fail = int(np.sum((x == t) & ~running))
        left *= 1 - fail / at_risk
        if kind == "NelsonAalen":
            used += fail / at_risk
        else:
            used += sum(1 / (at_risk - i) for i in range(fail))
        lasting.append(left if kind == "KaplanMeier" else math.exp(-used))
    knots, lasting_ = np.r_[0.0, ages], np.array(lasting)
    planned = float(10 ** rng.uniform(0, 3))
    unplanned = planned * float(10 ** rng.uniform(0.05, 2))
    part = NonRepairable(
        getattr(surv, kind).fit(x, c=running.astype(int)),
        planned_cost=planned,
        unplanned_cost=unplanned,
    )
    last = float(ages[-1])

    def lasts(t):
        return np.interp(t, knots, lasting_)

    def costs(rate, at):
        """The cost rate of replacing at each of the ages ``at``."""
        then, wide = np.exp(-rate * at), np.diff(at)
        paid = lasts(at[:-1]) - lasts(at[1:])
        if rate:
            paid = paid / wide * -np.diff(then) / rate
        served = summed(lambda t: np.exp(-rate * t) * lasts(t), at)
        served, paid = np.cumsum(served), np.cumsum(paid)
        cost = planned * then[1:] * lasts(at[1:]) + unplanned * paid
        return cost / served, served

    age = float(rng.uniform(0.05, 1)) * last
    cost, served = costs(0.0, np.unique(np.r_[knots[knots < age], age]))
    said = "NonRepairable."
    yield Answer(
        f"{said}cost_rate {kind}", lambda: part.cost_rate(age), cost[-1]
    )
    yield Answer(
        f"{said}avg_replacement_time {kind}",
        lambda: part.avg_replacement_time(age),
        served[-1],
    )
    rate = float(10 ** rng.uniform(-2, 0)) / last
    fine = np.unique(np.r_[knots, np.linspace(0, last, 30_001)])
    said += "optimal_replacement_policy"
    yield Answer(
        f"{said} cost_rate {kind}",
        lambda: part.optimal_replacement_policy().cost_rate,
        costs(0.0, fine)[0].min(),
    )
    yield Answer(
        f"{said} eac {kind}",
        lambda: part.optimal_replacement_policy(discount_rate=rate).eac,
        costs(rate, fine)[0].min(),
    )


# Systems with their numbers moved.


def moved(rng, lives: Dict[str, Life]):
    """Weibull lives, some with their scales and shapes moved, and the
    moves as levers."""
    values: Dict[tuple, float] = {}
    after = dict(lives)
    for name in rng.permutation(sorted(lives))[: max(1, len(lives) // 2)]:
        scale, shape = lives[name].numbers
        if rng.random() < 0.7:
            scale *= float(np.exp(rng.uniform(-1, 1)))
            values[str(name), "alpha"] = scale
        if rng.random() < 0.5 or (str(name), "alpha") not in values:
            shape *= float(np.exp(rng.uniform(-0.5, 0.5)))
            values[str(name), "beta"] = shape
        after[name] = dataclasses.replace(lives[name], numbers=(scale, shape))
    return after, values


def some_lives(rng, parts, mean: float) -> Dict[str, Life]:
    """A Weibull life for each part; one in three with some dead on arrival
    or some that never fail, or none failing before an age."""
    found = {}
    for part in parts:
        shape = float(np.exp(rng.uniform(np.log(0.6), np.log(5))))
        about = mean * float(np.exp(rng.uniform(-1, 1)))
        more = {}
        if rng.random() < 1 / 3:
            name = str(rng.choice(["at_once", "never", "offset"]))
            more[name] = float(rng.uniform(0.01, 0.4))
            if name == "offset":
                more[name] *= about
        scale = about / math.gamma(1 + 1 / shape)
        found[part] = Life("weibull", (scale, shape), **more)
    return found


@drawn("every state of the parts counted, their numbers moved")
def trees_and_networks_with_numbers_moved(rng):
    """A fault tree and a network with some lives' scales and shapes moved:
    their chances of failing after, and as they were."""
    mean = float(1000 * 10 ** rng.uniform(-2, 2))
    diagram = a_diagram(rng, int(rng.integers(2, 7)))
    joined = networks.a_network(rng, 6)
    for said, system, build in (
        (
            "FaultTree",
            diagram,
            lambda models: FaultTree.from_rbd(diagrams.built(diagram, models)),
        ),
        ("Network", joined, joined.given),
    ):
        lives = some_lives(rng, system.parts, mean)
        after, values = moved(rng, lives)
        given = build({name: life.model() for name, life in lives.items()})
        t = drawn_times(rng, mean, 4, 1e-3, 10.0)
        yield Answer(
            f"{said}.with_levers",
            lambda given=given, values=values, t=t: given.with_levers(
                values
            ).ff(t),
            System(system, after).fails(t),
        )
        yield Answer(
            f"{said}.with_levers as it was",
            lambda given=given, values=values, t=t: (
                given.with_levers(values),
                given.ff(t),
            )[1],
            System(system, lives).fails(t),
        )


@drawn("every part's failing in the first phase, the second or neither")
def missions_with_numbers_moved(rng):
    """A mission of two phases, each a diagram of the same parts, with some
    lives and a phase's length moved."""
    first, second = (a_diagram(rng, int(rng.integers(3, 5))) for _ in "ab")
    parts = sorted({*first.parts, *second.parts})
    mean = float(1000 * 10 ** rng.uniform(-2, 2))
    lives = some_lives(rng, parts, mean)
    after, values = moved(rng, lives)
    lengths = [float(x) for x in mean * 10 ** rng.uniform(-2, 0, 2)]
    ends = list(lengths)
    if rng.random() < 0.7:
        ends[1] = lengths[1] * float(np.exp(rng.uniform(-1, 1)))
        values[None, "phase.second.duration"] = ends[1]
    models = {name: life.model() for name, life in lives.items()}

    def built():
        phases = [
            (name, length, diagrams.built(diagram, only(diagram)))
            for name, length, diagram in zip(
                ("first", "second"), lengths, (first, second)
            )
        ]
        return PhasedMission(phases)

    def only(diagram):
        return {part: models[part] for part in diagram.parts}

    def flown(lives, lengths):
        """The chances that the mission is flown and that it fails. (A part
        runs from the mission's start, whichever phases need it, and fails
        for good.)"""
        one, two = lengths[0], sum(lengths)
        chances = {}
        for part in parts:
            fails = lives[part].fails
            at_one = float(fails(np.array(one)))
            by_two = float(fails(np.array(two)))
            left = float(lives[part].lasts(np.array(two)))
            chances[part] = (at_one, by_two - at_one, left)
        works = lost = 0.0
        for ended in itertools.product(range(3), repeat=len(parts)):
            chance = math.prod(
                chances[part][k] for part, k in zip(parts, ended)
            )
            when = dict(zip(parts, ended))
            if first.works({p for p in parts if when[p] > 0}) and (
                second.works({p for p in parts if when[p] > 1})
            ):
                works += chance
            else:
                lost += chance
        return works, lost

    mission = functools.cache(built)
    works, lost = flown(after, ends)
    changed = functools.cache(lambda: mission().with_levers(values))
    said = "PhasedMission.with_levers"
    yield Answer(said, lambda: changed().reliability(), works)
    yield Answer(said, lambda: changed().unreliability(), lost)
    yield Answer(
        said + " as it was",
        lambda: (changed(), mission().unreliability())[1],
        flown(lives, lengths)[1],
    )
