"""Units whose lives and repairs are gamma times of one rate.

However many of those come one after another, they take a gamma time together
too, of the sum of their shapes. So also with a guaranteed life before each
life, with some of the units dead on arrival, and from a unit that has just
failed, all that a unit does is in closed form, by how many live ones have
failed and how many dead ones among them: however soon after the units can
first fail, or are first back, where many do at once."""

import functools
from dataclasses import dataclass, replace
from typing import Iterator, NamedTuple, Optional, Tuple

import numpy as np
import surpyval as surv
from scipy.special import gammainc, gammaincc, gammaincinv, gammaln, xlogy

from repyability import NodeState, NonRepairable, RepairableRBD
from repyability.tests.accuracy.standard import Answer, drawn

HOW = "chances of gamma times, by how many have failed and were dead"
OVER_THE_FIRST = HOW + ", over when the first fails (quadrature)"

#: The dead ones counted: that many live ones never follow more.
_DEAD = np.arange(400.0)
#: The points of the Gauss-Legendre rule over when a used unit fails.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(80)


class Values(NamedTuple):
    """The failures by a time, how many there are and how many repairs end
    in a unit of time then, and the chance of being down."""

    failures: float
    failing: float
    mending: float
    down: float


def over(shape: np.ndarray, x: float) -> Tuple[np.ndarray, np.ndarray]:
    """The chance that a gamma time of each ``shape`` (0: none) and of rate 1
    is over by ``x``, and that it is not."""
    some = np.maximum(shape, np.finfo(float).tiny)
    none = shape == 0.0
    by, left = gammainc(some, x), gammaincc(some, x)
    return np.where(none, 1.0, by), np.where(none, 0.0, left)


def ending(shape: np.ndarray, x: float) -> np.ndarray:
    """Its density then."""
    if x <= 0.0:
        return np.zeros(shape.shape)
    some = np.where(shape > 0.0, shape, 1.0)
    dense = np.exp((some - 1.0) * np.log(x) - x - gammaln(some))
    return np.where(shape > 0.0, dense, 0.0)


@dataclass(frozen=True)
class OfOneRate:
    """A unit guaranteed for ``sure``, which then lasts a gamma time of
    ``shape``, and is repaired in one of shape ``mends``, both of ``rate``. A
    share ``dead`` of the units is dead on arrival. The one at 0 is new, or
    has ``failed`` just then, or is ``known`` to work (of a life of shape 1
    and no guarantee: whatever its age), or is ``used`` (and of no
    guarantee): it works at the age ``spent``, at a rate of 1. It is to be
    replaced at an ``age``, if any, that is past every time asked for: which
    changes nothing. A repair of shape 0 takes no time."""

    shape: float
    mends: float
    rate: float
    sure: float = 0.0
    dead: float = 0.0
    start: str = "new"
    age: Optional[float] = None
    spent: float = 0.0

    def _dead_among(self, live: int) -> np.ndarray:
        """The chance of so many dead ones before the ``live``-th live one
        (that may have some before it)."""
        n = _DEAD
        if live == 0:
            return np.where(n == 0.0, 1.0, 0.0)
        ways = gammaln(live + n) - gammaln(live) - gammaln(n + 1.0)
        chance = xlogy(n, self.dead) + live * np.log1p(-self.dead)
        return np.exp(ways + chance)

    def _failures(self, t: float) -> Iterator[tuple]:
        """The failures that may come by ``t``, for each number of dead ones
        before it: the chance of it, the shape of the gamma time to it, and
        how far that is on (at a rate of 1). First those of dead ones after
        so many live ones have failed, then the live one after them."""
        live, known = 0, int(self.start == "known")
        first = self.mends if self.start == "failed" else 0.0
        while live * self.sure <= t:
            x = self.rate * (t - live * self.sure)
            shape = first + live * self.shape + (_DEAD + live) * self.mends
            chance = self._dead_among(live + 1 - known)
            if live + 1 > known:
                yield chance * self.dead / (1.0 - self.dead), shape, x
            if live and np.all(over(shape - self.mends, x)[0] < 1e-18):
                return
            live += 1
            x = self.rate * (t - live * self.sure)
            if x < 0.0:
                return
            yield chance, shape + self.shape, x

    def values(self, t: float) -> Values:
        """What it does by ``t``, and then."""
        if self.start == "used":
            return self._used(t)
        found = np.zeros(4)
        if self.start == "failed":
            repair, x = np.array([self.mends]), self.rate * t
            found[2:] = self.rate * ending(repair, x)[0], over(repair, x)[1][0]
        for chance, shape, x in self._failures(t):
            by, left = over(shape, x)
            back, not_back = over(shape + self.mends, x)
            found += [
                chance @ by,
                self.rate * (chance @ ending(shape, x)),
                self.rate * (chance @ ending(shape + self.mends, x)),
                chance @ np.where(by < 0.5, by - back, not_back - left),
            ]
        return Values(*found)

    def _used(self, t: float) -> Values:
        """That of one ``used``: its own failure, and from then on what one
        that has just failed does, over when that is."""
        x, shape = self.rate * t, np.array([self.shape])
        lasts = over(shape, self.spent)[1][0]
        nodes, share = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS

        def in_time(end: float) -> Tuple[np.ndarray, np.ndarray]:
            """The rule's points from now until ``end``, and the chance that
            it fails about each: evenly in the log of its age, as how likely
            it is to fail goes as a power of that."""
            most = np.log1p(end / self.spent)
            own = self.spent * np.expm1(most * nodes)
            ages = self.spent + own
            dense = np.array([ending(shape, age)[0] for age in ages])
            return own, share * most * ages * dense / lasts

        by = in_time(x)[1].sum()
        # What it does soon after goes as powers of the time since: evenly,
        # in a power of it as small, where it fails in the later half.
        power = 4.0 / min(1.0, self.shape, self.mends or 1.0)
        since = 0.5 * x * nodes**power
        dense = [ending(shape, self.spent + x - s)[0] for s in since]
        later = share * power * 0.5 * x * nodes ** (power - 1.0)
        later = later * dense / lasts
        own, sooner = in_time(0.5 * x)
        failed = replace(self, start="failed")
        since = np.append(since, x - own)
        after = np.array([failed.values(s / self.rate) for s in since])
        then = np.append(later, sooner) @ after
        rate = self.rate * ending(shape, self.spent + x)[0] / lasts
        # (Mended at once, the dead ones that follow it fail as it does, and
        # it is no sooner down than it is up.)
        rate /= 1.0 - self.dead if self.mends == 0.0 else 1.0
        mending = rate if self.mends == 0.0 else 0.0
        return Values(*(then + np.array([by, rate, mending, 0.0])))

    def life(self):
        """Its life, as surpyval has it."""
        gamma = surv.Gamma.from_params
        return gamma([self.shape, self.rate], gamma=self.sure, f0=self.dead)

    def diagram(self) -> RepairableRBD:
        """It, as RePyability is given it."""
        repair = "instant"
        if self.mends:
            repair = surv.Gamma.from_params([self.mends, self.rate])
        spec = {"reliability": self.life(), "repairability": repair}
        if self.age is not None:
            spec["preventive"] = {"interval": self.age, "duration": "instant"}
        return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})

    @property
    def state(self) -> Optional[dict]:
        """How it is at 0, as RePyability is told it."""
        states = {
            "new": None,
            "failed": {"a": NodeState(alive=False)},
            "known": {"a": NodeState(age=0.3 / self.rate)},
            "used": {"a": NodeState(age=self.spent / self.rate)},
        }
        return states[self.start]


def a_unit(rng, guaranteed: bool) -> OfOneRate:
    """One within the range: its life no steeper, and its repair no longer,
    than the promise has them."""
    dead = float(rng.choice([0.0, rng.uniform(1e-3, 0.5)]))
    while True:
        shape = float(np.exp(rng.uniform(np.log(0.15), np.log(4.0))))
        mends = float(np.exp(rng.uniform(np.log(0.12), np.log(4.0))))
        most = 10.0 * np.sqrt(shape) - shape
        sure = float(rng.uniform(0.0, 1.0)) * most if guaranteed else 0.0
        if mends <= (1.0 - dead) * (sure + shape):
            break
    scale = float(10.0 ** rng.uniform(0.5, 3.5))
    return OfOneRate(shape, mends, 1.0 / scale, scale * sure, dead)


def to_an_age(rng, unit: OfOneRate, t: np.ndarray) -> OfOneRate:
    """The unit, or it with an age to be replaced at that is past each of the
    times ``t``."""
    if rng.random() < 0.5:
        return unit
    past = float(np.max(t) * rng.uniform(1.5, 5.0))
    return replace(unit, age=0.5 / unit.rate + past)


def what_it_does(unit: OfOneRate, t: np.ndarray):
    """The results of the unit at the times ``t``."""
    right = Values(*np.array([unit.values(x) for x in t]).T)
    given, state = functools.cache(unit.diagram), unit.state
    yield Answer(
        "RepairableRBD.failure_frequency",
        lambda: given().failure_frequency(t, state=state),
        right.failing,
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: given().point_unavailability(t, state=state),
        right.down,
    )
    yield Answer(
        "RepairableRBD.expected_events node_failures",
        lambda: given().expected_events(t, state=state).node_failures["a"],
        right.failures,
    )
    # (A slope in time, for a change in proportion to the time: of a
    # hundredth of the availability, or of what fails and what comes back.)
    turnover = right.mending + right.failing
    turnover = np.maximum(turnover, 0.01 * (1.0 - right.down) / t)
    yield Answer(
        "RepairableRBD.availability_rate rate",
        lambda: given().availability_rate(t, state=state).rate,
        right.mending - right.failing,
        size=turnover,
    )


@drawn(HOW)
def as_a_guaranteed_time_ends(rng):
    """Just before and soon after the times at which the units put in one
    after another, that no repair has made late, can first fail."""
    unit = a_unit(rng, guaranteed=True)
    scale = 1.0 / unit.rate
    after = scale * 10.0 ** rng.uniform(-7.0, 0.5, 9)
    after[:3] = -np.minimum(after[:3], 0.5 * unit.sure)
    t = unit.sure * rng.choice([1.0, 1.0, 2.0, 3.0], 9) + after
    yield from what_it_does(to_an_age(rng, unit, t), np.sort(t))


@drawn(HOW)
def in_its_first_moments(rng):
    """In the first moments of a unit that is new, or known to work, or has
    just failed, and over its first few lives."""
    unit = a_unit(rng, guaranteed=False)
    start = str(rng.choice(["new", "failed", "known"]))
    shape = 1.0 if start == "known" else unit.shape
    unit = replace(unit, start=start, shape=shape)
    t = np.sort(10.0 ** rng.uniform(-8.0, 1.0, 9) / unit.rate)
    unit = to_an_age(rng, unit, t)
    yield from what_it_does(unit, t)
    # As it starts, too, where that has a rate: only the one at 0 has had time
    # to fail, or, if it is dead on arrival or has failed, to be back.
    ends = [unit.mends] if start == "failed" else [unit.shape]
    if start == "new" and unit.dead:
        ends.append(unit.mends)
    if min(ends) >= 1.0:
        given, state = unit.diagram(), unit.state
        yield Answer(
            "RepairableRBD.availability_rate rate",
            lambda: given.availability_rate(np.r_[0.0, t], state=state).rate[
                0
            ],
            -unit.rate if start == "known" else 0.0,
            size=unit.rate,
        )


@drawn(OVER_THE_FIRST)
def soon_after_a_used_one_starts(rng):
    """In the first moments, and over the first few lives, of a unit that has
    been in service for a while: repaired, or replaced at once as it fails,
    by ones that may fail far sooner than it."""
    unit = a_unit(rng, guaranteed=False)
    at_once = bool(rng.random() < 0.5)
    spent = float(gammaincinv(unit.shape, rng.uniform(0.05, 0.95)))
    unit = replace(unit, start="used", spent=spent)
    if at_once:
        unit = replace(unit, mends=0.0)
    t = np.sort(10.0 ** rng.uniform(-7.0, 1.0, 7) / unit.rate)
    right = Values(*np.array([unit.values(x) for x in t]).T)
    given, state = functools.cache(unit.diagram), unit.state
    yield Answer(
        "RepairableRBD.expected_events node_failures",
        lambda: given().expected_events(t, state=state).node_failures["a"],
        right.failures,
    )
    yield Answer(
        "RepairableRBD.failure_frequency",
        lambda: given().failure_frequency(t, state=state),
        right.failing,
    )
    if at_once:
        part = NonRepairable(unit.life())
        yield Answer(
            "NonRepairable.failures",
            lambda: part.failures(t, age=spent / unit.rate).expected_failures,
            right.failures,
        )
    else:
        yield Answer(
            "RepairableRBD.point_unavailability",
            lambda: given().point_unavailability(t, state=state),
            right.down,
        )
