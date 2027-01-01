"""Lives that are not one distribution's: a unit given its readings, a
Bayesian fit's new unit, a life at its covariates and a component of known
states, each alone and beside plain parts in diagrams; how the models of
common causes split a failure; and some results that are only choices or
draws."""

import functools
import itertools
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import surpyval as surv
from scipy import special
from surpyval.degradation import LinearPath

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    Campaign,
    DegradingNode,
    JointNode,
    Leg,
    MarkovComponent,
    NonRepairable,
    NonRepairableRBD,
    Opportunities,
    Opportunity,
    PerfectReliability,
    PosteriorPredictive,
    RegressionNode,
    Repairable,
    RepairableRBD,
    RepairOrReplace,
    Shocks,
    StandbyModel,
)
from repyability.tests.accuracy import diagrams, money, networks, unrepaired
from repyability.tests.accuracy.lives import Fleet, halved, summed
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.unrepaired import (
    Counted,
    System,
    a_diagram,
    area,
    log_of,
    pieces,
    together,
)

#: Few enough of the units still up, or failed, that a share of them can
#: not be asked for the time it is reached at.
FEW = 1e-9


def some_times(rng, mean: float, count=6, first=-3.0, last=1.0) -> np.ndarray:
    """Times spread evenly by their logarithm, in shares of a ``mean``."""
    return mean * np.sort(10 ** rng.uniform(first, last, count))


def functions(said: str, ask, life, t, only="sf ff df hf Hf qf"):
    """The functions of a model that ``ask`` makes, at the times ``t``,
    beside those of the ``life`` it should have."""
    lasts, fails, density = life.lasts(t), life.fails(t), life.density(t)
    some = lasts > 1e-200
    hazard = density[some] / lasts[some]
    # A share is reached at a time that is sharp only where units fail.
    sharp = (fails > FEW) & (lasts > FEW)
    sharp &= t * density > 1e-2 * np.minimum(fails, lasts)
    right = {
        "sf": (t, lasts, 1.0),
        "ff": (t, fails, 1.0),
        "df": (t, density * t, t),
        "hf": (t[some], hazard * t[some], t[some]),
        "Hf": (t[some], log_of(lasts, fails)[some] * -1, 1.0),
        "qf": (fails[sharp], t[sharp], 1.0),
    }
    for name in only.split():
        at, value, times = right[name]
        if len(at):
            yield Answer(
                f"{said}.{name}",
                lambda name=name, at=at, by=times: by
                * getattr(ask(), name)(at),
                value,
            )


def about_when(life, shares) -> np.ndarray:
    """About the times by which these ``shares`` of a life have ended (near
    enough to ask at: what is right there is worked out at the time)."""
    shares = np.asarray(shares, float)
    low, high = np.full((2, len(shares)), [[-30.0], [30.0]])
    for _ in range(25):
        middle = (low + high) / 2
        early = life.fails(np.exp(middle)) < shares
        low, high = np.where(early, middle, low), np.where(early, high, middle)
    return np.exp(high)


def draws(result: str, ask, life, size: int):
    """The shares of ``size`` lifetimes, drawn by ``ask``, that have ended
    by some times at which a tenth to nine in ten of the ``life`` have."""
    least, most = float(life.fails(np.array([0.0]))[0]), 1 - life.never
    shares = least + (most - least) * np.array([0.1, 0.35, 0.65, 0.9])
    t = about_when(life, shares)
    fails, lasts = life.fails(t), life.lasts(t)
    found = functools.cache(ask)
    yield Answer(
        result,
        lambda: [np.mean(found() <= x) for x in t],
        fails,
        standard_error=np.sqrt(fails * lasts / size),
    )


# A life averaged over what its numbers may be.


@dataclass(frozen=True)
class Averaged:
    """The life of a unit whose numbers are one of many rows, each with its
    ``weights``: a ``kind`` of life with ``first`` and ``second`` (as a
    ``Life``'s numbers), an ``offset``, and the shares ``dead`` on arrival
    and that ``never`` fail, one each a row."""

    kind: str
    weights: np.ndarray
    first: np.ndarray
    second: np.ndarray
    offset: Any = 0.0
    dead: Any = 0.0
    lost: Any = 0.0

    def _each(self, t):
        x = np.asarray(t, float)[..., None] - self.offset
        x, a, b = np.maximum(x, 0.0), self.first, self.second
        with np.errstate(all="ignore"):
            if self.kind == "weibull":
                used = (x / a) ** b
                lasts, fails = np.exp(-used), -np.expm1(-used)
                dense = b * used / x * lasts
            elif self.kind == "lognormal":
                z = (np.log(x) - a) / b
                lasts, fails = special.ndtr(-z), special.ndtr(z)
                dense = np.exp(-z * z / 2) / (x * b * math.sqrt(2 * math.pi))
            else:
                lasts = special.gammaincc(a, b * x)
                fails = special.gammainc(a, b * x)
                dense = a * np.log(b * x) - b * x - special.gammaln(a)
                dense = np.exp(dense) / x
        return lasts, fails, np.where((x > 0) & (lasts > 0), dense, 0.0)

    @property
    def _later(self):
        return 1.0 - self.dead - self.lost

    def lasts(self, t):
        return (self.lost + self._later * self._each(t)[0]) @ self.weights

    def fails(self, t):
        return (self.dead + self._later * self._each(t)[1]) @ self.weights

    def density(self, t):
        return (self._later * self._each(t)[2]) @ self.weights

    @property
    def never(self) -> float:
        return float(np.sum(self.weights * self.lost))

    @property
    def bends(self):
        return {float(x) for x in np.unique(self.offset) if x > 0}

    @property
    def mean(self) -> float:
        """The mean life, were none never to fail."""
        a, b = self.first, self.second
        each = {
            "weibull": lambda: a * special.gamma(1 + 1 / b),
            "lognormal": lambda: np.exp(a + b * b / 2),
            "gamma": lambda: a / b,
        }[self.kind]()
        return float(self.weights @ ((1 - self.dead) * (self.offset + each)))


def a_posterior(rng, mean: float, rows: Optional[int] = None, extras=True):
    """A Bayesian fit made of rows of numbers, and the life of a new unit;
    with ``extras`` one in two has an offset, a share dead on arrival or
    one that never fails, a different one in each row."""
    kind = str(rng.choice(["weibull", "lognormal", "gamma"]))
    if rows is None:
        rows = int(rng.choice([4, 40, 400, 2500]))
    wide = float(rng.uniform(0.02, 0.3))
    around = np.exp(wide * rng.standard_normal((2, rows)))
    if kind == "weibull":
        shape = math.exp(rng.uniform(math.log(0.6), math.log(5.0))) * around[1]
        scale = mean / special.gamma(1 + 1 / shape) * around[0]
        numbers, family = (scale, shape), surv.Weibull
    elif kind == "lognormal":
        sigma = math.exp(rng.uniform(math.log(0.15), math.log(1.2)))
        sigma = sigma * around[1]
        numbers = np.log(mean * around[0]) - sigma**2 / 2, sigma
        family = surv.LogNormal
    else:
        stages = math.exp(rng.uniform(math.log(0.5), math.log(20.0)))
        stages = stages * around[1]
        numbers = (stages, stages / (mean * around[0]))
        family = surv.Gamma
    names, columns = list(family.parameter_names), list(numbers)
    more: Dict[str, np.ndarray] = {}
    which = str(rng.choice(["offset", "dead", "lost", "two"]))
    if extras and rng.random() < 0.5:
        if which in ("offset", "two"):
            more["offset"] = mean * rng.uniform(0.02, 0.5) * around[0]
            names.append("gamma")
            columns.append(more["offset"])
        if which in ("dead", "two"):
            more["dead"] = rng.uniform(0.01, 0.4) * rng.uniform(0.7, 1, rows)
            names.append("f0")
            columns.append(more["dead"])
        if which == "lost":
            more["lost"] = rng.uniform(0.01, 0.4) * rng.uniform(0.7, 1, rows)
            names.append("lfp_p")
            columns.append(1 - more["lost"])
    weights = np.full(rows, 1 / rows)
    given = {}
    if rng.random() < 0.5:
        weights = rng.uniform(0.1, 1, rows)
        given["weights"] = weights = weights / weights.sum()
    life = Averaged(kind, weights, *numbers, **more)
    # The share that never fails is of those that are not dead on arrival.
    fit = surv.bayes.BayesianParametric.from_draws(
        family, np.column_stack(columns), names, **given
    )
    return fit, life


def of_a_new_unit(ask, life, t, size=2000):
    """All that a posterior's life is asked for."""
    said = "PosteriorPredictive"
    yield from functions(said, ask, life, t)
    mean = math.inf if life.never else life.mean
    yield Answer(said + ".mean", lambda: ask().mean(), mean)
    lasts = life.lasts(t)
    left = lasts[:-1] > FEW
    yield Answer(
        said + ".cs",
        lambda: ask().cs(np.diff(t)[left], t[:-1][left]),
        (lasts[1:] / np.maximum(lasts[:-1], 1e-300))[left],
    )

    def drawn_lives():
        np.random.seed(1)
        return ask().random(size)

    yield from draws(said + ".random", drawn_lives, life, size)


@drawn("each row's life by its formula, averaged by the rows' weights")
def a_posterior_of_rows(rng):
    """A new unit's life, given rows of the numbers it may have."""
    mean = float(1000 * 10 ** rng.uniform(-3, 2))
    fit, life = a_posterior(rng, mean)
    ask = functools.cache(lambda: PosteriorPredictive(fit))
    yield from of_a_new_unit(ask, life, some_times(rng, mean))
    if life.never:
        share = 1 - life.never * rng.uniform(0, 0.99)
        yield Answer(
            "PosteriorPredictive.qf",
            lambda: math.isinf(ask().qf(share)),
            True,
        )
    dead = float(np.sum(life.weights * life.dead))
    if dead:
        share = dead * rng.uniform(0.01, 0.99)
        yield Answer("PosteriorPredictive.qf", lambda: ask().qf(share), 0.0)


@drawn("each row's life by its formula, averaged by the rows' weights")
def a_posterior_s_worn_unit(rng):
    """Whether a unit of some age gets through a while longer, given rows of
    the numbers its life may have: by the runs of its costs, and by a
    campaign's."""
    mean = float(1000 * 10 ** rng.uniform(-3, 2))
    fit, life = a_posterior(rng, mean)
    age, used = mean * 10 ** rng.uniform([-1, -1.5], [1, 0.5])
    now, then = life.lasts(np.array([age, age + used]))
    if now < 1e-290:
        return
    share, runs = then / now, {"mc_samples": 10_000, "seed": 1}
    asked = {"method": "simulate", **runs}
    error = math.sqrt(share * (1 - share) / runs["mc_samples"])

    def costs():
        part = NonRepairable(fit, unplanned_cost=1.0)
        found = part.cost_distribution(used, age=age, **asked)
        return found.failure_probabilities[0]

    def flown():
        alone = NonRepairableRBD([("in", "x"), ("x", "out")], {"x": fit})
        leg = Leg("on", alone, duration=used)
        campaign = Campaign([leg], {"it": {"x": age}})
        return campaign.completion(**asked).campaign["it"]

    said = " simulated, of an age"
    for result, ask in (
        ("NonRepairable.cost_distribution", costs),
        ("Campaign.completion", flown),
    ):
        yield Answer(result + said, ask, share, standard_error=error)


@drawn("each point's life by its formula, averaged over the posterior given")
def a_fit_by_bayes(rng):
    """A new unit's life, given surpyval's fit to some failures and units
    still running: the average over the posterior that the fit carries (how
    close that is to the exact one is the fit's own matter)."""
    scale = float(1000 * 10 ** rng.uniform(-1, 1))
    count = int(rng.integers(4, 40))
    x = scale * rng.weibull(float(rng.uniform(0.8, 4)), count)
    until = scale * float(rng.uniform(0.7, 2.0))
    running = x > until
    x = np.minimum(x, until)
    if running.all():
        x[0], running[0] = until / 2, False
    middle = math.log(scale) + float(rng.uniform(-0.5, 0.5))
    wide = float(rng.uniform(0.3, 1.0))
    least, most = float(rng.uniform(0.4, 0.75)), float(rng.uniform(4.2, 8))
    try:
        fit = surv.Weibull.fit_bayes(
            x,
            c=running.astype(int),
            priors={
                "alpha": surv.LogNormal.from_params([middle, wide]),
                "beta": surv.Uniform.from_params([least, most]),
            },
        )
    except ValueError:  # (surpyval's grid cannot follow it: another)
        yield from a_fit_by_bayes(rng)
        return
    # (But for the points next to impossible, at the ends of its grid.)
    some = fit.posterior.weights > 1e-30
    scales, shapes = fit.posterior.points[some].T
    life = Averaged("weibull", fit.posterior.weights[some], scales, shapes)
    ask = functools.cache(lambda: PosteriorPredictive(fit))
    t = some_times(rng, scale, 6, -2, 0.7)
    yield from of_a_new_unit(ask, life, t)


@problem("closed form: a gamma of rates over an exponential is a Lomax")
def failures_at_a_rate_not_known():
    """Three failures in 750 hours, the rate thought before them to be
    from a gamma distribution of 2 failures in 500 hours: a new unit lasts
    past t with the chance (1250 / (1250 + t)) ** 5 (the distribution of
    K. S. Lomax, Business failures, J. Am. Stat. Assoc. 49, 1954)."""
    ask = functools.cache(
        lambda: PosteriorPredictive(
            surv.Exponential.fit_bayes(
                [100, 250, 400],
                priors={"failure_rate": surv.Gamma.from_params([2.0, 500.0])},
            )
        )
    )

    class Lomax:
        never = 0.0
        mean = 1250 / 4

        def lasts(self, t):
            return np.exp(-5 * np.log1p(t / 1250))

        def fails(self, t):
            return -np.expm1(-5 * np.log1p(t / 1250))

        def density(self, t):
            return 5 / 1250 * np.exp(-6 * np.log1p(t / 1250))

    t = np.array([1e-9, 1e-3, 1.0, 100.0, 1e3, 1e4, 1e6])
    yield from of_a_new_unit(ask, Lomax(), t)


# A life at its covariates.


@functools.cache
def fitted(name: str):
    """A regression of two covariates, for its numbers to be set."""
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 1, (40, 2))
    x = rng.weibull(2.0, 40) * np.exp(-z @ [0.4, 0.2])
    return getattr(surv, name).fit(x, Z=z)


@dataclass(frozen=True)
class AtLoad:
    """A ``base`` life under the ``loads`` in turn, each from its place in
    ``since`` on, as a ``family`` of regression has it. Proportional
    hazards and additive ones multiply the hazard by the load or add it,
    an accelerated life runs its clock that many times as fast, and
    proportional odds multiply the odds of lasting: its hazard at any time
    is the one it would have had were the load always what it is now."""

    base: unrepaired.Life
    family: str
    since: Tuple[float, ...]
    loads: Tuple[float, ...]
    never: float = 0.0

    def _spans(self, t):
        """Each load, and the time each of ``t`` spends under it, from when
        to when."""
        ends = (*self.since[1:], math.inf)
        for load, a, b in zip(self.loads, self.since, ends):
            yield load, np.minimum(t, a), np.minimum(t, b)

    def _used(self, t):
        """The cumulative hazard, and the chance of failing by then."""
        base = self.base
        if self.family == "AFT":
            t = sum(load * (b - a) for load, a, b in self._spans(t))
            return -log_of(base.lasts(t), base.fails(t)), base.fails(t)
        total = np.zeros(np.shape(t))
        for load, a, b in self._spans(t):
            total = total + self._hazard(b, load) - self._hazard(a, load)
        return total, -np.expm1(-total)

    def _hazard(self, t, load):
        """The cumulative hazard were the load always this one."""
        p, q = self.base.lasts(t), self.base.fails(t)
        if self.family == "PO":
            both = q + load * p
            return -log_of(load * p / both, q / both)
        used = -log_of(p, q)
        return used * load if self.family == "PH" else used + load * t

    def lasts(self, t):
        return np.exp(-self._used(np.asarray(t, float))[0])

    def fails(self, t):
        return self._used(np.asarray(t, float))[1]

    def density(self, t):
        t = np.asarray(t, float)
        now = np.array(self.loads)[np.searchsorted(self.since, t, "right") - 1]
        base = self.base
        if self.family == "AFT":
            at = sum(load * (b - a) for load, a, b in self._spans(t))
            return now * base.density(at)
        p, q = base.lasts(t), base.fails(t)
        with np.errstate(all="ignore"):
            rate = base.density(t) / p
        if self.family == "PH":
            rate = rate * now
        elif self.family == "PO":
            rate = rate / (q + now * p)
        else:
            rate = rate + now
        lasts = self.lasts(t)
        return np.where(lasts > 0, rate * lasts, 0.0)

    @property
    def bends(self):
        return {x for x in self.since if x > 0}

    @functools.cached_property
    def mean(self) -> float:
        end = 100 * self.base.mean
        while self.lasts(np.array([end]))[0] > 1e-18:
            end *= 2
        return float(area(self.lasts, [0.0, *self.bends, end]))


def at_a_load(rng, mean: float, steady=False):
    """A regression node and the life that it should have."""
    kind = str(rng.choice(["Weibull", "Exponential", "LogNormal", "Gamma"]))
    family = str(rng.choice(["PH", "AFT", "PO", "AH"]))
    if kind == "Weibull":
        shape = math.exp(rng.uniform(math.log(0.5), math.log(6)))
        numbers: Tuple[float, ...] = mean / math.gamma(1 + 1 / shape), shape
    elif kind == "Exponential":
        numbers = (1 / mean,)
    elif kind == "LogNormal":
        sigma = math.exp(rng.uniform(math.log(0.15), math.log(1.3)))
        numbers = math.log(mean) - sigma**2 / 2, sigma
    else:
        stages = math.exp(rng.uniform(math.log(0.4), math.log(30)))
        numbers = stages, stages / mean
    effects = rng.uniform(-1, 1, 2)
    if family == "AH":
        effects = np.abs(effects) / mean
    model = fitted(kind + family).with_params([*numbers, *effects])
    steps = 1 if steady or rng.random() < 0.5 else int(rng.integers(2, 5))
    given = rng.uniform(0, 1.5, (steps, 2))
    since = np.r_[0.0, np.sort(mean * rng.uniform(0.02, 1.5, steps - 1))]
    loads = given @ effects
    if family != "AH":
        loads = np.exp(loads)
    life = AtLoad(
        unrepaired.Life(kind.lower(), numbers),
        family,
        tuple(map(float, since)),
        tuple(map(float, loads)),
    )
    if steps == 1:
        return RegressionNode(model, covariates=given[0]), life
    schedule = surv.StepSchedule.from_changepoints(since, given)
    return RegressionNode(model, schedule=schedule), life


@drawn("the baseline's formulas at each load in turn")
def lives_at_covariates(rng):
    """A part under one load, or one after another."""
    mean = float(1000 * 10 ** rng.uniform(-3, 2))
    node, life = at_a_load(rng, mean)
    t = some_times(rng, mean)
    yield from functions("RegressionNode", lambda: node, life, t, "sf ff")
    yield Answer("RegressionNode.mean", node.mean, life.mean)

    def lifetimes():
        np.random.seed(1)
        return node.random(1000)

    yield from draws("RegressionNode.random", lifetimes, life, 1000)


@drawn("the shares and the Weibull life written out")
def shares_at_covariates(rng):
    """A part whose covariates set its scale and the share of its kind that
    never fails, or that is dead on arrival. A positive coefficient is a
    shorter life, so of a scale it is taken off."""
    mean = float(1000 * 10 ** rng.uniform(-1, 1))
    never = bool(rng.random() < 0.5)
    share = rng.uniform(0.05, 0.35)
    given = rng.uniform(0, 1, (80, 2))
    x = mean * rng.weibull(float(rng.uniform(0.7, 4)), 80)
    x *= np.exp(given @ rng.uniform(-0.5, 0.5, 2))
    some = rng.random(80) < share
    some[:4] = True
    x[some] = 1.1 * x.max() if never else 0.0
    if never:
        fitter = surv.MixtureCure(surv.Weibull)
        model = fitter.fit(x, given, c=some.astype(int))
    else:
        model = surv.ZeroInflated(surv.Weibull).fit(x, given)
    numbers = dict(zip(model.parameter_names, map(float, model.params)))
    scale, shape = numbers["alpha"], numbers["beta"]
    which = "lfp_p" if never else "f0"
    now = numbers[which]
    effects = {
        name: np.array([numbers[f"{name}_coef_{i}"] for i in range(2)])
        for name in ("alpha", which)
    }
    z = rng.uniform(0, 1, 2)
    now = float(special.expit(special.logit(now) + z @ effects[which]))
    life = unrepaired.Life(
        "weibull",
        (scale * math.exp(-z @ effects["alpha"]), shape),
        at_once=0.0 if never else now,
        never=1 - now if never else 0.0,
    )
    node = RegressionNode(model, covariates=z)
    t = some_times(rng, mean)
    yield from functions("RegressionNode", lambda: node, life, t, "sf ff")
    # (A unit dead on arrival lasts 0.)
    mean = math.inf if never else (1 - now) * life.mean
    yield Answer("RegressionNode.mean", node.mean, mean)

    def lifetimes():
        np.random.seed(1)
        return node.random(1000)

    yield from draws("RegressionNode.random", lifetimes, life, 1000)


@problem("closed form: exp(-50 / 100 - 50 / 25), and its integral")
def a_load_doubled():
    """A constant failure rate of 1 in 100 at a load of 1, and four times
    that at a load of 2, which it is put under after 50 hours."""
    model = fitted("ExponentialPH").with_params([0.0025, math.log(4), 0.0])
    schedule = surv.StepSchedule.from_changepoints([0, 50], [[1, 0], [2, 0]])
    node = RegressionNode(model, schedule=schedule)
    yield Answer("RegressionNode.sf", lambda: node.sf(100.0), math.exp(-2.5))
    yield Answer("RegressionNode.ff", lambda: node.ff(1e-9), 1e-11)
    half = math.exp(-0.5)
    yield Answer(
        "RegressionNode.mean", node.mean, 100 * (1 - half) + 25 * half
    )


# A unit given its readings.


@functools.cache
def fitted_together(survival: str):
    """A joint model of readings and lives, for its numbers to be set: a
    straight path whose start and slope vary from unit to unit, or its
    start alone (``"PH level"``)."""
    rng = np.random.default_rng(3)
    items = []
    for k in range(60):
        start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        load = float(k % 2)
        life = 100 * rng.weibull(2.0) * math.exp(-0.9 * (start - 2))
        life *= math.exp(-0.3 * load)
        ages = np.arange(0.0, min(life, 120.0), 10.0)
        read = start + rate * ages + rng.normal(0, 0.2, ages.size)
        end = "observed" if life < 120 else "right_censored"
        items.append(
            surv.ItemLifetime(
                k,
                **{end: min(life, 120.0)},
                markers=dict(zip(ages, read)),
                covariates={"load": load},
            )
        )
    fitter = {
        "PH": surv.WeibullJointPH,
        "AFT": surv.WeibullJointAFT,
        "PH level": surv.JointPH(surv.Weibull, LinearPath, varying="a"),
    }[survival]
    return fitter.fit(surv.SurpyvalData.from_items(items))


#: Points and weights over a standard normal, 9 deviations each way.
DEVIATES = np.linspace(-9, 9, 121)
BELL = np.exp(-(DEVIATES**2) / 2) / np.exp(-(DEVIATES**2) / 2).sum()


@dataclass(frozen=True)
class Watched:
    """What is left of the life of a unit of ``age``, given its ``read``ings
    ``((age, value), ...)``. Its reading is ``a + b t``, and noise of the
    deviation ``noise``; from unit to unit ``a`` and ``b`` are normal, of the
    ``means`` and the ``spread``s and correlation. Its hazard is a Weibull's
    of ``scale`` and ``shape`` times ``exp(load + effect (a + b t -
    level))``, or with ``faster`` its clock runs that many times as fast."""

    means: Tuple[float, float]
    spread: Tuple[float, float, float]
    noise: float
    scale: float
    shape: float
    load: float
    effect: float
    level: float
    age: float = 0.0
    read: Tuple[Tuple[float, float], ...] = ()
    faster: bool = False
    never: float = 0.0
    bends = frozenset()

    @functools.cached_property
    def _units(self):
        """The starts and the slopes that the unit may have, a row for each
        slope, with the chance of each given the readings: normal still,
        and by the rule for a straight line's coefficients."""
        sa, sb, along = self.spread
        both = np.array([[sa**2, along * sa * sb], [along * sa * sb, sb**2]])
        means = np.array(self.means)
        for t, value in self.read:
            # One reading after another (Kalman's gain).
            x = np.array([1.0, t])
            gain = both @ x / (x @ both @ x + self.noise**2)
            means = means + gain * (value - x @ means)
            both = both - np.outer(gain, x @ both)
        wide = math.sqrt(max(both[1, 1], 0.0))
        if not sb:
            a = means[0] + math.sqrt(both[0, 0]) * DEVIATES
            return a[None], np.array([means[1]]), BELL[None]
        b = means[1] + wide * DEVIATES
        slope = both[0, 1] / both[1, 1]
        rest = math.sqrt(both[0, 0] - slope * both[0, 1])
        a = means[0] + slope * (b - means[1])
        a = a[:, None] + rest * DEVIATES
        return a, b, np.outer(BELL, BELL)

    def _run(self, t):
        """What the hazard has come to by each age ``t`` for each slope, but
        for the start's share, and its rate there."""
        t = np.asarray(t, float)[:, None]
        rises = self.effect * self._units[1]
        k = self.shape
        by = math.exp(self.load - self.effect * self.level)
        with np.errstate(all="ignore"):
            grown = np.exp(rises * t)
            if self.faster:
                run = np.where(rises == 0, t, np.expm1(rises * t) / rises)
                total = (by * run / self.scale) ** k
                return total, np.where(run > 0, k * total / run * grown, 0.0)
            # The integral of k s^(k-1) e^(cs): an incomplete gamma function
            # where c is below 0, and Kummer's where it is not.
            down = np.where(rises < 0, -rises, 1.0)
            total = np.where(
                rises < 0,
                special.gamma(k + 1) * special.gammainc(k, down * t) / down**k,
                # (From e^300 on it has long failed.)
                np.where(
                    rises * t > 300,
                    np.inf,
                    t**k
                    * special.hyp1f1(k, k + 1, np.clip(rises * t, 0, 300)),
                ),
            )
            rate = np.where(t > 0, k * t ** (k - 1) * grown, 0.0)
        return by * total / self.scale**k, by * rate / self.scale**k

    def _means(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        found = np.empty((3, len(t)))
        a, _, chance = self._units
        power = self.effect * (self.shape if self.faster else 1.0)
        starts = np.exp(power * a)
        then = self._run([self.age])[0][0]
        kept = chance * np.exp(-starts * then[:, None])
        whole = kept.sum()
        for i in range(0, len(t), 64):
            total, rate = self._run(self.age + t[i : i + 64])
            with np.errstate(all="ignore"):
                more = (total - then)[:, :, None] * starts
                left = np.exp(-more)
                hazard = np.nan_to_num(rate[:, :, None] * starts * left)
            for j, each in enumerate((left, -np.expm1(-more), hazard)):
                found[j, i : i + 64] = (each * kept).sum((1, 2)) / whole
        return found

    def lasts(self, t):
        return self._means(t)[0]

    def fails(self, t):
        return self._means(t)[1]

    def density(self, t):
        return self._means(t)[2]

    @functools.cached_property
    def mean(self) -> float:
        """(Of a unit whose slope is known, and not below 0.)"""
        assert not self.spread[1] and self.means[1] >= 0
        return float(area(self.lasts, pieces(_OfScale(self))))


class _OfScale:
    """A ``Watched`` life with its scale for its mean, to start from."""

    def __init__(self, life):
        self.lasts, self.never, self.bends = life.lasts, 0.0, ()
        self.mean = life.scale


def a_watched_unit(rng, mean: float, level=False):
    """A unit's node, and the life it should have left. With ``level`` the
    slope is the same for all."""
    kind = "PH level" if level else str(rng.choice(["PH", "PH", "AFT"]))
    model = fitted_together(kind)
    start = (float(rng.uniform(1, 4)), float(rng.uniform(0, 0.5)))
    slope = float(rng.uniform(0.2, 3)) / mean, 0.0
    spread = (
        float(rng.uniform(0.1, 0.7)),
        0.0 if level else slope[0] * float(rng.uniform(0.1, 0.6)),
        0.0 if level else float(rng.uniform(-0.6, 0.6)),
    )
    noise = float(rng.uniform(0.05, 0.5))
    shape, load = float(rng.uniform(0.8, 4)), float(rng.uniform(-0.5, 1))
    effect = float(rng.uniform(0.2, 2.0))
    numbers = [*start, *slope, *spread, noise, mean, shape, load, effect]
    if level:
        numbers = [*start, *slope, spread[0], *numbers[7:]]
    z = float(rng.integers(0, 2))
    of_all = dict(
        spread=spread,
        noise=noise,
        scale=mean,
        shape=shape,
        load=load * z,
        effect=effect,
        level=float(model.marker_reference),
        faster=kind == "AFT",
    )
    means = start[0] + z * start[1], slope[0]
    # The unit itself, and an age that one like it lives to.
    a = rng.normal(means[0], spread[0])
    b = rng.normal(means[1], spread[1])
    itself = Watched((a, b), **{**of_all, "spread": (1e-9, 0.0, 0.0)})
    lived = float(about_when(itself, [rng.uniform(0.05, 0.9)])[0])
    age = 0.0 if rng.random() < 0.2 else lived
    count = int(rng.integers(0, 9)) if age else 0
    ages = np.sort(age * rng.uniform(0, 1, count))
    read = a + b * ages + rng.normal(0, noise, count)
    readings = dict(zip(map(float, ages), map(float, read)))
    life = Watched(means, age=age, read=tuple(readings.items()), **of_all)
    more = {"markers": readings, "age": age} if age else {}
    if age and not readings:
        del more["markers"]

    def ask():
        # (Made each time it is asked, as it warns when it is made.)
        return JointNode(model.with_params(numbers), Z={"load": z}, **more)

    return ask, life


@drawn("the starts and slopes a unit may have, added up over a fine grid")
def units_given_their_readings(rng):
    """What is left of a unit's life, given its readings so far."""
    mean = float(1000 * 10 ** rng.uniform(-1, 1))
    ask, life = a_watched_unit(rng, mean, level=rng.random() < 0.3)
    middle = float(about_when(life, [0.5])[0])
    t = some_times(rng, middle, 6, -3, 0.5)
    yield from functions("JointNode", ask, life, t)
    if not life.spread[1]:
        yield Answer("JointNode.mean", lambda: ask().mean(), life.mean)

    def lifetimes():
        np.random.seed(1)
        return ask().random(200)

    yield from draws("JointNode.random", lifetimes, life, 200)


@problem("closed form: a Weibull life that has lasted to its age")
def readings_that_say_nothing():
    """A unit of 400 hours whose readings have nothing to do with its
    life: what is left of a Weibull life of scale 1,000 and shape 2.5."""
    numbers = [2.0, 0.0, 0.001, 0.0, 0.4, 3e-4, 0.1, 0.2, 1000.0, 2.5, 0, 0]
    ask = functools.cache(
        lambda: JointNode(
            fitted_together("PH").with_params(numbers),
            Z={"load": 1.0},
            markers={0.0: 2.1, 300.0: 2.9},
            age=400.0,
        )
    )
    t = np.array([1e-3, 1.0, 100.0, 600.0, 2000.0])
    used = ((400 + t) / 1000) ** 2.5 - 0.4**2.5
    rate = 2.5 / 1000 * ((400 + t) / 1000) ** 1.5
    for name, right in (
        ("sf", np.exp(-used)),
        ("ff", -np.expm1(-used)),
        ("Hf", used),
        ("hf", rate),
        ("df", rate * np.exp(-used)),
    ):
        yield Answer(
            f"JointNode.{name}",
            lambda name=name: getattr(ask(), name)(t),
            right,
        )
    # (The upper incomplete gamma function, from the 400 hours on.)
    k = 1 / 2.5
    left = special.gammaincc(k, 0.4**2.5) * math.gamma(k) * k * 1000
    yield Answer(
        "JointNode.mean", lambda: ask().mean(), left * math.exp(0.4**2.5)
    )


# A component of known states.


@dataclass(frozen=True)
class Stated:
    """A component that moves between states at constant ``rates`` (a row
    for each it leaves), from the chances ``start``, and works in the
    first ``works`` of them. Followed by the Poisson number of steps it has
    taken by a time, at a rate that none leaves a state faster than: every
    term is positive. With no way back from the others it is a life."""

    rates: np.ndarray
    start: np.ndarray
    works: int
    never = 0.0
    bends = frozenset()

    def chances(self, t):
        """The chance of each state (a column) at each of ``t``."""
        t = np.atleast_1d(np.asarray(t, float))
        fastest = self.rates.sum(1).max()
        step = self.rates / fastest
        step = step + np.diag(1 - step.sum(1))
        # Whole eights of steps, on average, by powers of what eight do.
        eights, rest = np.divmod(fastest * t, 8.0)
        eight = self._after(step, np.full(len(step), 8.0), np.eye(len(step)))
        rows = np.tile(self.start, (len(t), 1))
        for bit in range(int(eights.max()).bit_length()):
            odd = eights // 2.0**bit % 2 == 1
            rows[odd] = rows[odd] @ eight
            eight = eight @ eight
            eight /= eight.sum(1, keepdims=True)
        return self._after(step, rest, rows)

    @staticmethod
    def _after(step, x, rows):
        """Each of ``rows`` after ``x`` steps on average (8 or fewer)."""
        total = term = rows * np.exp(-x)[:, None]
        for k in range(1, 50):
            term = term @ step * (x / k)[:, None]
            total = total + term
        return total

    def lasts(self, t):
        return self.chances(t)[:, : self.works].sum(1)

    def fails(self, t):
        return self.chances(t)[:, self.works :].sum(1)

    def density(self, t):
        ends = self.rates[: self.works, self.works :].sum(1)
        return self.chances(t)[:, : self.works] @ ends

    @functools.cached_property
    def mean(self) -> float:
        out = np.diag(self.rates.sum(1)) - self.rates
        k = self.works
        spent = np.linalg.solve(out[:k, :k].T, self.start[:k])
        return float(spent.sum())

    @functools.cached_property
    def long_run(self) -> np.ndarray:
        """The share of the time in each state, in the long run."""
        out = self.rates - np.diag(self.rates.sum(1))
        balance = np.vstack([out.T[:-1], np.ones(len(out))])
        return np.linalg.solve(balance, np.eye(len(out))[-1])

    def component(self, levels=None) -> MarkovComponent:
        names = [f"state {i}" for i in range(len(self.start))]
        given: Dict[str, Any] = {"up": names[: self.works]}
        if levels is not None:
            given = {"capacity": dict(zip(names, map(float, levels)))}
        return MarkovComponent(
            names,
            {
                (names[i], names[j]): float(self.rates[i, j])
                for i, j in zip(*np.nonzero(self.rates))
            },
            start=dict(zip(names, map(float, self.start))),
            **given,
        )


def some_states(rng, mean: float, mended: bool, apart=3.0, dead=True):
    """States drawn, with a way through them all and others at random, from
    a working one or a mixture, that a share may start failed in."""
    works, failed = int(rng.integers(1, 4)), int(rng.integers(1, 3))
    n = works + failed
    rates = np.zeros((n, n))
    speeds = 10 ** rng.uniform(-apart / 2, apart / 2, (n, n)) / mean
    for i, j in itertools.permutations(range(n), 2):
        if i >= works and not mended:
            continue
        if j == (i + 1) % n or rng.random() < 0.3:
            rates[i, j] = speeds[i, j]
    if not mended:
        # Each failed state is failed into from a working one.
        for j in range(works, n):
            i = int(rng.integers(works))
            rates[i, j] = speeds[i, j]
    start = np.zeros(n)
    start[0] = 1.0
    if dead and rng.random() < 0.5:
        start = rng.uniform(0.05, 1, n)
        start[works:] *= rng.uniform(0.01, 0.5)
        start /= start.sum()
    return Stated(rates, start, works)


@drawn("the steps between the states, by their Poisson number")
def states_from_a_mixture(rng):
    """A component of known states that may start in any, failed ones too:
    as a life, and with a way back."""
    mean = float(1000 * 10 ** rng.uniform(-4, 2))
    apart = float(rng.uniform(1, 5))
    life = some_states(rng, mean, False, apart)
    said = "MarkovComponent"
    one = functools.cache(life.component)
    t = some_times(rng, min(life.mean, 100 * mean), 6, -5, 0.8)
    yield from functions(said, one, life, t)
    yield Answer(said + ".mean", lambda: one().mean(), life.mean)
    yield from draws(
        said + ".random", lambda: one().random(3000, seed=1), life, 3000
    )
    unit = some_states(rng, mean, True, apart)
    levels = np.zeros(len(unit.start))
    levels[: unit.works] = rng.integers(1, 4, unit.works)
    two = functools.cache(lambda: unit.component(levels))
    t = some_times(rng, mean, 5, -4, 1)
    each = unit.chances(t)
    yield Answer(
        said + ".capacity_distribution",
        lambda: two().capacity_distribution(t).probabilities,
        [each[:, levels == level].sum(1) for level in np.unique(levels)],
    )
    up = unit.long_run[: unit.works]
    yield Answer(
        said + ".stage_fractions",
        lambda: two().stage_fractions(),
        up / up.sum(),
    )


@problem("closed form: two exponential times, one after the other")
def two_states_then_failed():
    """A unit that wears after 1,000 hours on average and then fails after
    50, one in ten worn when it is put in, and one in twenty failed."""
    a, b, t = 1e-3, 0.02, np.array([1e-6, 1.0, 30.0, 1e3, 1e4])
    rates = np.array([[0, a, 0], [0, 0, b], [0, 0, 0]])
    life = Stated(rates, np.array([0.85, 0.1, 0.05]), 2)
    first, second = np.exp(-a * t), np.exp(-b * t)
    lasts = 0.85 * (first + a / (b - a) * (first - second)) + 0.1 * second
    worn = 0.85 * a / (b - a) * (first - second) + 0.1 * second
    one = functools.cache(life.component)
    said = "MarkovComponent."
    yield Answer(said + "sf", lambda: one().sf(t), lasts)
    yield Answer(said + "ff", lambda: one().ff(t), 1 - lasts)
    yield Answer(said + "Hf", lambda: one().Hf(t), -np.log(lasts))
    yield Answer(said + "df", lambda: one().df(t), b * worn)
    yield Answer(said + "mean", lambda: one().mean(), 0.85 * 1050 + 0.1 * 50)
    yield Answer(said + "qf", lambda: one().qf(1 - lasts[2:]), t[2:])
    yield Answer(said + "qf", lambda: one().qf([0.0, 0.03]), [0.0, 0.0])


# A component that wears down.


@drawn("each unit's stages followed; or the two lives convolved")
def worn_and_still_going(rng):
    """The chance that a component that wears through two stages, and has
    lasted to an age, lasts some time more."""
    mean = float(1000 * 10 ** rng.uniform(-1, 1))
    stages = [
        unrepaired.a_life(rng, mean * float(10 ** rng.uniform(-0.7, 0.3)))
        for _ in range(2)
    ]
    age, more = mean * 10 ** rng.uniform(-1.5, 0.5, 2)

    def lasts(t):
        """The first stage lasts to ``t``, or ends at some time before it
        and the second lasts what is left."""
        first, second = stages
        ends = {x for x in (*first.bends, t) if 0 <= x <= t}
        ends |= {t - x for x in second.bends if x < t}

        def over(x):
            return first.density(x) * second.lasts(np.maximum(t - x, 0.0))

        found = float(area(over, [0.0, *ends], ends=True))
        found += first.at_once * float(second.lasts(np.array([t]))[0])
        return found + float(first.lasts(np.array([t]))[0])

    before = lasts(age)
    if before > 1e-6:
        yield Answer(
            "DegradingNode.cs",
            lambda: DegradingNode(
                [(2.0, stages[0].model()), (1.0, stages[1].model())]
            ).cs(more, age),
            lasts(age + more) / before,
        )


@drawn("the two lives convolved, each worked out by itself")
def one_of_them_after_another(rng):
    """Two of these lives, one after the other: a unit and its cold spare,
    and a component that wears through two stages."""
    mean = float(1000 * 10 ** rng.uniform(-1, 1))
    lives, models = [], []
    # (A unit given its readings takes the package 20 seconds or more.)
    for kind in rng.choice(["fit", "load", "states"], 2, replace=False):
        about = mean * float(10 ** rng.uniform(-0.7, 0.3))
        if kind == "fit":
            model, life = a_posterior(rng, about, rows=5)
            model = PosteriorPredictive(model)
        elif kind == "load":
            model, life = at_a_load(rng, about)
        else:
            life = some_states(rng, about, False, apart=1.0)
            model = life.component()
        lives.append(life)
        models.append(model)
    first, second = lives
    dead = float(np.ravel(first.fails(np.array([0.0])))[0])

    def over(t):
        """The chance that both have ended by ``t``, and that not."""
        ends = {0.0, t, *(x for x in first.bends if x < t)}
        ends |= {t - x for x in second.bends if x < t}

        def after(x):
            rest = np.maximum(t - x, 0.0)
            each = second.fails(rest), second.lasts(rest)
            return (first.density(x) * np.array(each)).T

        found = area(after, sorted(ends), ends=True, tolerance=1e-7)
        now = np.array([t])
        ended = found[0] + dead * second.fails(now)[0]
        left = found[1] + dead * second.lasts(now)[0]
        return ended, left + first.lasts(now)[0]

    t = some_times(rng, mean, 4, -2.5, 0.7)
    fails, lasts = np.array([over(x) for x in t]).T
    never = first.never or second.never
    whole = math.inf if never else first.mean + second.mean
    if rng.random() < 0.5:
        said, make = "StandbyModel", lambda: StandbyModel(models)
    else:
        stages = [*zip((2.0, 1.0), models)]
        said, make = "DegradingNode", lambda: DegradingNode(stages)
    made = functools.cache(make)
    yield Answer(said + ".sf", lambda: made().sf(t), lasts)
    yield Answer(said + ".ff", lambda: made().ff(t), fails)
    yield Answer(said + ".mean", lambda: made().mean(), whole)


# Common causes.


def of_each_size(kind: str, numbers, m: int, testing="staggered"):
    """Q_k / Q for each number k of parts failed, by the textbook: the MGL
    letters 1, beta, gamma, ..., 0 multiplied up, or the alpha factors."""
    ways = [math.comb(m - 1, k - 1) for k in range(1, m + 1)]
    if kind == "beta":
        return [1 - numbers[0], *[0.0] * (m - 2), numbers[0]]
    if kind == "mgl":
        letters = [1.0, *numbers, 0.0]
        return [
            math.prod(letters[:k]) * (1 - letters[k]) / ways[k - 1]
            for k in range(1, m + 1)
        ]
    if testing == "staggered":
        return [alpha / way for alpha, way in zip(numbers, ways)]
    total = sum(k * alpha for k, alpha in enumerate(numbers, 1))
    return [
        k * alpha / total / way
        for k, (alpha, way) in enumerate(zip(numbers, ways), 1)
    ]


def as_split(said: str, model, parts, q, alone, shared):
    """A model's split of the chances ``q``: each part's own failures, and
    the chance of each set of parts failing together."""
    ask = functools.cache(lambda: model.decompose(parts, q))
    yield Answer(said, lambda: ask()[0], alone)

    def by_set():
        found: Dict[frozenset, Any] = {}
        for members, chance in ask()[1]:
            found[members] = found.get(members, 0.0) + chance
        assert found.keys() <= shared.keys()
        return [found.get(members, 0.0 * q) for members in shared]

    yield Answer(said, by_set, list(shared.values()))


@drawn("the textbook's formulas, and every set of causes counted")
def failures_split(rng):
    """How the models of common causes split a chance of failing: by its
    share, or by the failure rate, with one cause at most or any of them."""
    m = int(rng.integers(2, 5))
    parts = [f"p{i}" for i in range(m)]
    q = np.sort(10 ** rng.uniform(-9, -0.05, 5))
    kind = str(rng.choice(["beta", "mgl", "alpha"]))
    way = str(rng.choice(["share", "independent", "rate"]))
    options: Dict[str, Any] = {}
    if way == "rate":
        options["basis"] = "rate"
    elif way == "share" and kind != "beta":
        options["shocks"] = "exclusive"
    if kind == "beta":
        numbers = [float(rng.uniform(0.001, 0.5))]
        model: Any = BetaFactor(numbers[0], **options)
        said, each = "BetaFactor", of_each_size("beta", numbers, m)
    elif kind == "mgl":
        numbers = list(map(float, rng.uniform(0.001, 0.9, m - 1)))
        model = MGL(*numbers, **options)
        said, each = "MGL", of_each_size("mgl", numbers, m)
    else:
        numbers = 10 ** rng.uniform(-4, -1, m)
        numbers[0] = 1 - numbers[1:].sum()
        testing = str(rng.choice(["staggered", "non-staggered"]))
        model = AlphaFactor(list(numbers), testing=testing, **options)
        said, each = "AlphaFactor", of_each_size("alpha", numbers, m, testing)

    if "shocks" in options:
        # (Of causes whose chances add up to more than 1, more than one
        # strikes now and then: there is no such group.)
        q = q[
            q * sum(math.comb(m, k) * each[k - 1] for k in range(2, m + 1)) < 1
        ]

    def chance(share):
        """The chance that a cause of this share of the failures has
        struck."""
        return -np.expm1(share * np.log1p(-q)) if way == "rate" else share * q

    sets = [
        frozenset(some)
        for k in range(2, m + 1)
        for some in itertools.combinations(parts, k)
    ]
    struck = {some: chance(each[len(some) - 1]) for some in sets}
    if "shocks" not in options:
        # What the causes that have struck fail between them.
        causes = [(some, 1 - p, p) for some, p in struck.items() if p.any()]
        counted = together(causes)
        struck = {some: counted.get(some, 0.0) + 0.0 * q for some in sets}
    yield from as_split(
        said + ".decompose", model, parts, q, chance(each[0]), struck
    )


@problem("closed form: the letters for three and for four parts, by hand")
def groups_of_three_and_four():
    """The chances of one, two, three and four parts failing together."""
    q, (b, c, d) = np.array([1e-3]), (0.1, 0.5, 0.9)
    three = [(1 - b) * q, b * (1 - c) / 2 * q, b * c * q]
    four = [
        (1 - b) * q,
        b * (1 - c) / 3 * q,
        b * c * (1 - d) / 3 * q,
        b * c * d * q,
    ]
    for model, each in (
        (MGL(b, c, shocks="exclusive"), three),
        (MGL(b, c, d, shocks="exclusive"), four),
    ):
        parts = list("abcd"[: len(each)])
        shared = {
            frozenset(some): each[k - 1]
            for k in range(2, len(each) + 1)
            for some in itertools.combinations(parts, k)
        }
        yield from as_split("MGL.decompose", model, parts, q, each[0], shared)


@drawn("the shocks thinned: each part failed or spared, by its chance")
def shocks_thinned(rng):
    """The rate at which shocks fail exactly each set of a group's parts."""
    m = int(rng.integers(2, 7))
    parts = [f"p{i}" for i in range(m)]
    rate = float(10 ** rng.uniform(-9, 0))
    p = 1.0 if rng.random() < 0.15 else float(10 ** rng.uniform(-3, 0))
    all_of = float(10 ** rng.uniform(-9, 0)) if rng.random() < 0.5 else 0.0
    if rng.random() < 0.1:
        rate, all_of = 0.0, all_of or 1e-6
    right: Counter = Counter()
    for spared in itertools.product((False, True), repeat=m):
        some = tuple(part for part, x in zip(parts, spared) if not x)
        if some:
            each = math.prod(1 - p if x else p for x in spared)
            right[some] += rate * each
    right[tuple(parts)] += all_of
    right = Counter({some: r for some, r in right.items() if r})

    def by_set():
        found = Counter()
        for some, each in Shocks(rate, p, all_of).causes(parts):
            found[some] += each
        assert found.keys() == right.keys()
        return [found[some] / right[some] for some in right]

    yield Answer("Shocks.causes", by_set, np.ones(len(right)))


# What to do, and what is drawn.


def frailty(fleet: Fleet, failures: int, ended: int, last: float) -> float:
    """The mean frailty of a unit given its history: how often it failed by
    its ``last`` age, and whether it was written off then."""
    k = 1 / fleet.varies
    w = np.linspace(-60, 8, 200_001)
    u = np.exp(w)
    used = u * (last / fleet.often) ** fleet.faster
    used += u**fleet.ties * (last / fleet.lasts) ** fleet.wears
    logs = (k + failures + ended * fleet.ties) * w - k * u - used
    chance = np.exp(logs - logs.max())
    return float(u @ chance / chance.sum())


@drawn("quadrature over the frailties and over the time ahead")
def units_of_a_fitted_fleet(rng):
    """What to do with each of some units of a fleet that a model was
    fitted to: keep mending it, or replace it."""
    often = float(1000 * 10 ** rng.uniform(-1, 1))
    lasts = often * float(rng.uniform(2, 5))
    truth = surv.JointFrailty.from_params(
        (often, float(rng.uniform(1.2, 2.5))),
        (lasts, float(rng.uniform(1.5, 3))),
        float(rng.uniform(0.2, 0.8)),
        float(rng.uniform(0.3, 1.5)),
    )
    until = lasts * float(rng.uniform(0.6, 1.2))
    rows = truth.random(40, end=until, random_state=int(rng.integers(10**6)))
    model = surv.JointFrailty.fit(**rows)
    a, b, c, d, varies, ties = map(float, model.params)
    mend, replace = 10 ** rng.uniform(0, 2), 10 ** rng.uniform(1.5, 3)
    fail = replace * float(10 ** rng.uniform(-2, 0))
    fleet = Fleet(a, b, c, d, varies, ties, mend + fail, replace + fail)
    if varies < 0.02 or fleet.spread > 3 or not 0 <= ties < 3:
        yield from units_of_a_fitted_fleet(rng)  # (not in the range)
        return
    plan = RepairOrReplace(
        model, repair_cost=mend, replacement_cost=replace, failure_cost=fail
    )
    names = [int(i) for i in rng.choice(np.unique(rows["i"]), 3, False)]
    ages = {name: until * float(rng.uniform(0.3, 1)) for name in names}
    ask = functools.cache(lambda: plan.unit_decisions(ages, uncertainty=False))
    for name, age in ages.items():
        own = rows["i"] == name
        failures = int(
            np.sum(own & (rows["c"] == 0) & (rows["terminal"] == 0))
        )
        ended = int(np.sum(own & (rows["terminal"] == 1)))
        last = float(rows["x"][own].max())
        u = frailty(fleet, failures, ended, last)
        one = np.array([u]), np.ones(1)
        decided = functools.partial(lambda name: ask()[name], name)
        said = "RepairOrReplace.unit_decisions "
        yield Answer(said + "frailty", lambda d=decided: d().frailty, u)
        kept, time = fleet.kept(one, age)
        counts = fleet.counted(one, age, fail + replace)

        # The best a new unit does is the fleet's own problem
        # (single_parts.mended_or_replaced); here it is as given.
        def saved(cost, time, given):
            return replace + given.fleet_cost_rate * time - cost

        yield Answer(
            said + "keep_cost_rate",
            lambda d=decided: d().keep_cost_rate,
            kept / time,
        )
        size = replace + kept
        yield Answer(
            said + "keep_saving",
            lambda d=decided, kept=kept, time=time: d().keep_saving
            - saved(kept, time, d()),
            0.0,
            size,
        )
        yield Answer(
            said + "failure_count_saving",
            lambda d=decided, counts=counts: d().failure_count_saving
            - max(saved(*each, d()) for each in counts),
            0.0,
            size,
        )


@drawn("the power law's closed forms")
def replaced_at_a_count(rng):
    """The count of failures to replace a unit at, each mended as it
    was."""
    scale = float(10 ** rng.uniform(0, 5))
    power = float(rng.uniform(0.6, 5))
    mend = float(10 ** rng.uniform(0, 4))
    renew = mend * float(10 ** rng.uniform(0.01, 2.5))
    most = int(rng.choice([10, 30, 60]))
    unit = Repairable(surv.CrowAMSAA.from_params([scale, power]))
    unit.set_repair_and_overhaul_costs(cr=mend, co=renew)
    n = np.arange(1, most + 1)
    times = np.exp(special.gammaln(n + 1 / power) - special.gammaln(n))
    rates = (mend * (n - 1) + renew) / (scale * times)
    yield Answer(
        "Repairable.find_optimal_replacement_failure_count",
        lambda: rates[
            unit.find_optimal_replacement_failure_count(max_failures=most) - 1
        ],
        rates.min(),
    )


@drawn("each life's own formula")
def one_event_after_another(rng):
    """A part's failures and replacements, in turn as they are drawn."""
    mean = float(1000 * 10 ** rng.uniform(-2, 2))
    life = unrepaired.a_life(rng, mean)
    mended = unrepaired.a_life(rng, mean * 0.1, plain=True)
    part = NonRepairable(life.model(), mended.model())
    size = 400

    @functools.cache
    def events():
        np.random.seed(1)
        part.reset()
        found = [part.next_event() for _ in range(2 * size)]
        assert [works for _, works in found] == [False, True] * size
        return np.array([time for time, _ in found]).reshape(size, 2)

    said = "NonRepairable.next_event "
    yield from draws(said + "failure", lambda: events()[:, 0], life, size)
    yield from draws(said + "repair", lambda: events()[:, 1], mended, size)


@drawn("each price written out")
def prices_at_opportunities(rng):
    """What a replacement costs at a stop, on another day and at a
    failure."""
    part, fail, down = map(float, 10 ** rng.uniform(0, 5, 3))
    job, out = map(float, rng.uniform(0.5, 40, 2))
    lengths = [float(x) for x in rng.uniform(0.5, 60, 3)]
    any_day = bool(rng.random() < 0.7)
    stops = [
        Opportunity(
            f"stop {i}", period=float(rng.uniform(100, 900)), duration=x
        )
        for i, x in enumerate(lengths)
    ]
    ask = functools.cache(
        lambda: NonRepairable.opportunity_prices(
            Opportunities(stops, any_day=any_day),
            replacement_cost=part,
            replacement_duration=job,
            failure_cost=fail,
            failure_duration=out,
            downtime_cost=down,
        )
    )
    said = "NonRepairable.opportunity_prices"
    fits = [part for x in lengths if x >= job]
    planned, unplanned = part + down * job, fail + down * out
    yield Answer(
        said,
        lambda: [row.price for row in ask().rows if row.used],
        [*fits, *[planned] * any_day, unplanned],
    )
    yield Answer(
        said,
        lambda: [
            ask().planned_cost,
            ask().unplanned_cost,
            ask().opportunity_cost,
        ],
        [planned, unplanned, part],
    )


@drawn(networks.HOW)
def one_network_or_another(rng):
    """How much longer one network keeps its ends joined than another."""
    mean = float(1000 * 10 ** rng.uniform(-3, 2))
    one, other = (networks.a_system(rng, 5, mean) for _ in range(2))
    means = one[0].mean, other[0].mean
    if all(map(math.isinf, means)):
        yield from one_network_or_another(rng)  # (no difference)
        return
    result = "Network.compare"
    right = means[0] - means[1]
    size = sum(means)
    ask = functools.cache(lambda: one[1].compare(other[1]))
    yield Answer(result, lambda: ask().estimate, right, size)
    if math.isfinite(size):
        yield diagrams.simulated(
            result,
            lambda: one[1].compare(
                other[1], mc_samples=4000, seed=1, method="simulate"
            ),
            right,
        )


@drawn("a renewal equation, its step halved until two agree")
def switched_in_a_diagram(rng):
    """When to turn a diagram's one unit from one load to another, each
    failure mended at once for a price: the worth simulated of never
    turning it, of turning it at once, and at the time chosen."""
    scale, shape, by_load, model = money.a_way_of_running(rng)
    until = scale * float(10 ** rng.uniform(-0.3, 0.2))
    loads = np.sort(rng.uniform(0, 1.0, 2))
    speeds = tuple(np.exp(by_load * loads))
    price, earned = 1000.0, 1000.0 / scale
    earns = earned * np.array([1.0, float(rng.uniform(1, 3))])
    rate = float(rng.choice([0.0, rng.uniform(0, 0.5) / until]))
    unit = {
        "reliability": model,
        "repairability": "instant",
        "replace_cost": price,
        "covariates": surv.StepSchedule.from_changepoints([0.0], [[0.0]]),
    }
    ask = functools.cache(
        lambda: RepairableRBD(
            [("s", "a"), ("a", "t")], {"a": unit}
        ).best_switch_time(
            {"a": [[load] for load in loads]},
            list(earns),
            until,
            discount_rate=rate,
            mc_samples=100,
            seed=1,
            scan=3,
        )
    )

    def worth(switch):
        """What it earns, less what its failures cost."""
        ends = np.unique([0.0, switch, until])
        run = money.Run(scale, shape, (0.0, switch), speeds, 0.0, 0.0)
        failures, up = halved(
            lambda n: run.follow(ends, rate, n), 16, agree=1e-5, most=6
        )
        return float(earns[int(switch <= 0) :][: len(up)] @ up) - (
            price * float(failures.sum())
        )

    said = "RepairableRBD.best_switch_time "
    for name, switch, runs in (
        ("never_switch", lambda: until, "never_switch_samples"),
        ("switch_at_once", lambda: 0.0, "switch_at_once_samples"),
        ("", lambda: ask().switch_time, "samples"),
    ):
        yield Answer(
            said + (name and name + "_") + "npv",
            lambda name=name: getattr(ask(), (name and name + "_") + "npv"),
            worth(switch()),
            standard_error=lambda _, runs=runs: np.std(getattr(ask(), runs))
            / math.sqrt(100),
        )


# All of them together.


@drawn("every state of the parts counted, each life worked out by itself")
def in_a_diagram(rng):
    """A diagram with a unit given its readings, one of a Bayesian fit, one
    at its covariates, one of known states and a plain one."""
    diagram = a_diagram(rng, 5)
    mean = float(1000 * 10 ** rng.uniform(-1, 1))

    def about():
        return mean * math.exp(rng.uniform(-0.7, 0.7))

    joint, watched = a_watched_unit(rng, about(), level=True)
    fit, new = a_posterior(rng, about(), rows=5)
    node, loaded = at_a_load(rng, about())
    stated = some_states(rng, about(), False, apart=1.0)
    plain = unrepaired.a_life(rng, about())
    lives = dict(
        zip(
            [str(part) for part in rng.permutation(diagram.parts)],
            (watched, new, loaded, stated, plain),
        )
    )
    given = [joint(), fit, node, stated.component(), plain.model()]
    system = System(diagram, lives)
    rbd = diagrams.built(diagram, dict(zip(lives, given)))
    t = some_times(rng, mean, 5, -3, 0.7)
    works, fails = system.works(t), system.fails(t)
    said = "NonRepairableRBD."
    yield Answer(said + "sf", lambda: rbd.sf(t), works)
    yield Answer(said + "ff", lambda: rbd.ff(t), fails)
    yield Answer(said + "reliability", lambda: rbd.reliability(t), works)
    yield Answer(said + "unreliability", lambda: rbd.unreliability(t), fails)
    yield Answer(
        said + "mean_time_to_failure", rbd.mean_time_to_failure, system.mean
    )


class Renewed:
    """A unit as new after each repair, on a grid of ``n`` steps up to
    ``until``: the chance that it is down and the failures expected by each
    point. What happens in a step is spread evenly over it, against the
    exact means of the life's and the repair's chances over a step."""

    def __init__(self, life, mended, until: float, n: int):
        at = np.linspace(0, until, n + 1)
        h = until / n
        x, w = np.polynomial.legendre.leggauss(12)

        def means(of):
            """The mean of a function over each step (its first cut finer,
            for one that rises there as a power)."""
            ages = at[:-1, None] + h * (1 + x) / 2
            found = np.r_[0.0, of(ages.ravel()).reshape(ages.shape) @ w / 2]
            found[1] = (
                summed(of, h * np.r_[0, np.geomspace(1e-12, 1, 60)]).sum() / h
            )
            return found

        ended, over = life.fails(at), means(life.fails)
        out, off = mended.lasts(at), means(mended.lasts)
        dead = ended[0]
        failures, back = np.zeros(n + 1), np.zeros(n + 1)
        down = np.zeros(n + 1)
        failures[0], down[0] = dead, dead
        more, mends = np.zeros(n + 1), np.zeros(n + 1)
        for k in range(1, n + 1):
            # In step i it fails more[i] times and is back mends[i] times.
            fails = ended[k] + mends[1:k] @ over[k:1:-1]
            still = dead * out[k] + more[1:k] @ off[k:1:-1]
            # failures = fails + m over; down = still + (failures - before)
            # off; back = failures - down = back before + m.
            before = failures[k - 1]
            a = 1 - off[1]
            m = a * fails + before * off[1] - still - back[k - 1]
            m /= 1 - a * over[1]
            failures[k] = fails + m * over[1]
            more[k], mends[k] = failures[k] - before, m
            down[k] = still + more[k] * off[1]
            back[k] = back[k - 1] + m
        self.failures, self.down = failures, down
        self.up = 1 - down


class StatedUnit:
    """A component of known states with a way back, on the same grid. One
    that starts in a failed state is down, and has not failed yet."""

    def __init__(self, stated: Stated, until: float, n: int):
        each = stated.chances(np.linspace(0, until, n + 1))
        k = stated.works
        self.up, self.down = each[:, :k].sum(1), each[:, k:].sum(1)
        rate = each[:, :k] @ stated.rates[:k, k:].sum(1)
        inside = (rate[1:] + rate[:-1]) / 2 * until / n
        self.failures = np.r_[0.0, np.cumsum(inside)]


@drawn("every state of the units counted, each followed in small steps")
def in_a_repaired_diagram(rng):
    """A diagram of units mended as new, whose lives are a Bayesian fit's,
    one at its covariates and one of known states, beside one of known
    states that is its own repair."""
    diagram = a_diagram(rng, 4)
    mean = float(1000 * 10 ** rng.uniform(-1, 1))
    lives: Dict[str, Any] = {}
    nodes: Dict[str, Any] = {}
    names = [str(part) for part in rng.permutation(diagram.parts)]
    for name, kind in zip(names, ("fit", "load", "life", "states")):
        about = mean * math.exp(rng.uniform(-0.7, 0.7))
        if kind == "states":
            unit = some_states(rng, about, True, apart=1.0)
            lives[name], nodes[name] = (unit, None), unit.component()
            continue
        if kind == "fit":
            model, life = a_posterior(rng, about, rows=5)
        elif kind == "load":
            node, life = at_a_load(rng, about, steady=True)
            model = node.model.at(node.covariates)
        else:
            life = some_states(rng, about, False, apart=1.0)
            model = life.component()
        mended = unrepaired.a_life(
            rng, about * float(10 ** rng.uniform(-2, -0.3)), plain=True
        )
        lives[name] = life, mended
        nodes[name] = {"reliability": model, "repairability": mended.model()}
    nodes |= {vote: PerfectReliability for vote in diagram.votes}
    nodes |= diagram.same
    rbd = RepairableRBD(diagram.edges, nodes, k=diagram.votes)
    counted = Counted(diagram.parts, diagram.works)
    until = mean * float(10 ** rng.uniform(-0.7, 0.5))

    def followed(n):
        units = {
            name: (
                StatedUnit(life, until, n)
                if mended is None
                else Renewed(life, mended, until, n)
            )
            for name, (life, mended) in lives.items()
        }
        p = {name: unit.up for name, unit in units.items()}
        q = {name: unit.down for name, unit in units.items()}
        down = counted.chances(p, q)[1]
        critical = counted.birnbaum(p, q)
        # At 0 those dead on arrival fail, all at once.
        early = {name: q[name][0] * (lives[name][1] is None) for name in q}
        late = {name: 1 - chance for name, chance in early.items()}
        failures = down[0] - counted.chances(late, early)[1]
        for name, unit in units.items():
            both = (critical[name][1:] + critical[name][:-1]) / 2
            failures = failures + both @ np.diff(unit.failures)
        return np.array(
            [
                down[-1],
                (down[1:] + down[:-1]).sum() * until / n / 2,
                failures,
                *(unit.failures[-1] for unit in units.values()),
            ]
        )

    down, downtime, failures, *each = halved(followed, 128, 2e-5, 6)
    said = "RepairableRBD."
    yield Answer(
        said + "point_unavailability",
        lambda: rbd.point_unavailability(until),
        down,
    )
    events = functools.cache(lambda: rbd.expected_events(until))
    said += "expected_events "
    yield Answer(
        said + "system_downtime",
        lambda: events().system_downtime,
        downtime,
        whole=until,
    )
    yield Answer(
        said + "system_failures", lambda: events().system_failures, failures
    )
    yield Answer(
        said + "node_failures",
        lambda: [events().node_failures[name] for name in lives],
        each,
    )
    # In the long run one that never fails is never down.
    p, q, often = {}, {}, {}
    for name, (life, mended) in lives.items():
        if mended is None:
            share, k = life.long_run, life.works
            p[name], q[name] = share[:k].sum(), share[k:].sum()
            often[name] = share[:k] @ life.rates[:k, k:].sum(1)
        elif life.never:
            p[name], q[name], often[name] = 1.0, 0.0, 0.0
        else:
            cycle = life.mean + mended.mean
            p[name], q[name] = life.mean / cycle, mended.mean / cycle
            often[name] = 1 / cycle
    critical = counted.birnbaum(p, q)
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        counted.chances(p, q)[1],
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        lambda: mean * rbd.system_failure_frequency(),
        mean * sum(critical[name] * often[name] for name in lives),
    )
