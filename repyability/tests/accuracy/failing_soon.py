"""Units replaced at an age that often fail as soon as they are put in.

Of a gamma life of a small shape many units fail at once, again and again,
and those come to their age just after the ones on schedule do. The time that
``n`` lives take together is a gamma one of ``n`` times the shape, so the
units put in by any time are sums of its chances: over how many have failed
and how many have been replaced, less the lives longer than the age. A
repair and a replacement take a fixed time or none.

``test_failing_soon.py`` holds it to a simulation written there.
"""

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np
import surpyval as surv
from scipy.special import comb, gammainc, gammaincc, gammaln
from scipy.stats import binom

from repyability import RepairableRBD
from repyability.tests.accuracy.standard import Answer, drawn

HOW = "sums of gamma lives, by how many failed and were replaced"
_X, _W = np.polynomial.legendre.leggauss(30)
_X, _W = (1.0 + _X) / 2.0, _W / 2.0


@dataclass(frozen=True)
class FailingSoon:
    """A gamma life of ``shape`` and ``rate``, new at 0 and replaced at
    ``age``; a repair takes ``repair`` and a replacement ``replacing``.
    A share ``dead`` of the units is dead on arrival."""

    shape: float
    rate: float
    age: float
    repair: float = 0.0
    replacing: float = 0.0
    dead: float = 0.0

    @property
    def _same(self) -> float:
        """How far apart rounding may put two times that are the same: what
        falls at a time is not before it."""
        return 1e-11 * self.age

    def _ended(self, n: int, left: np.ndarray) -> np.ndarray:
        """The chance that ``n`` lives one after another are over before each
        of the times ``left``: so many of them of units not dead on arrival."""
        if not self.dead:
            return gammainc(n * self.shape, self.rate * np.maximum(left, 0.0))
        live = np.arange(n + 1)
        chances = binom.pmf(live, n, 1.0 - self.dead)
        live, chances = live[chances > 1e-14], chances[chances > 1e-14]
        # (The more of them, the less likely they are over.)
        most = gammainc(
            np.maximum(live, 1) * self.shape, 2.0 * self.rate * self.age
        )
        likely = (live == 0) | (most > 1e-14)
        live, chances = live[likely], chances[likely]
        over = np.maximum(left, 0.0)[..., None]
        lives = np.maximum(live, 1) * self.shape
        within = np.where(live > 0, gammainc(lives, self.rate * over), 1.0)
        return np.where(left > self._same, within @ chances, 0.0)

    def _uncut(self, turns: int, t: np.ndarray) -> np.ndarray:
        """The units put in before ``t``, were none replaced, each of the
        ``turns`` following the last at any one of its units."""
        t = np.asarray(t, dtype=float)
        out, n = (t > self._same).astype(float), 0
        while True:
            n += 1
            ended = self._ended(n, t - n * self.repair)
            more = comb(n + turns - 1, n) * ended
            out += more
            if n > 5 and np.all(more <= 1e-12):
                return out

    def _cut(self, turns: int, t: float) -> float:
        """The same, with the lives longer than the age left out: up to one
        of them ends by ``t``, before twice the age."""
        out = float(self._uncut(turns, np.array(t)))
        past = t - self.repair - self.age
        if past <= 0.0:
            return out
        # As many are put in at once at 0, and after each of the first repairs:
        # closer and closer to each from after it.
        starts = self.repair * np.arange(12.0 if self.repair else 1.0)
        starts = starts[starts < past]
        length = np.diff(np.append(starts, past))[:, None]
        after = length * _X ** (1.0 / self.shape)
        weight = _W * after / (self.shape * _X)
        before = starts[:, None] + after
        life = self.rate * (self.age + past - before)
        dense = np.exp(
            (self.shape - 1.0) * np.log(life) - life - gammaln(self.shape)
        )
        dense = dense * self.rate * self._uncut(turns + 1, before)
        return out - turns * (1.0 - self.dead) * float(np.sum(weight * dense))

    @property
    def _reaches(self) -> float:
        """The chance that a new unit comes to its age."""
        comes = float(gammaincc(self.shape, self.rate * self.age))
        return (1.0 - self.dead) * comes

    def put_in(self, t: float) -> float:
        """The units put in before ``t``, the first one too."""
        assert t < 2.0 * self.age
        out, n = 0.0, 0
        while t - n * (self.age + self.replacing) > self._same:
            left = t - n * (self.age + self.replacing)
            out += self._reaches**n * self._cut(n + 1, left)
            n += 1
        return out

    def replaced(self, t: float) -> float:
        """The replacements before ``t``."""
        if t <= self.age + self._same:
            return 0.0
        return self._reaches * self.put_in(t - self.age)

    def failed(self, t: float) -> float:
        """The failures before ``t``: of those put in a repair later, all but
        the first and those that followed a replacement."""
        later = t + self.repair
        return self.put_in(later) - 1.0 - self.replaced(later - self.replacing)

    def failing(self, t: float, since: float) -> float:
        """How fast it fails at ``t``, which is so long ``since`` the last
        time that units were put in together."""
        d = 1e-4 * since
        at = [self.failed(t + k * d) for k in (-2, -1, 1, 2)]
        return (at[0] - 8.0 * at[1] + 8.0 * at[2] - at[3]) / (12.0 * d)

    def down(self, t: float) -> float:
        """The chance that it is down at ``t``: since a failure, or in a
        replacement."""
        out = 0.0
        if self.repair:
            out += self.failed(t) - self.failed(t - self.repair)
        if self.replacing:
            out += self.replaced(t) - self.replaced(t - self.replacing)
        return out

    def diagram(self) -> RepairableRBD:
        """It, as RePyability is given it."""

        def lasting(time: float) -> Any:
            if not time:
                return "instant"
            return surv.ExactEventTime.from_params([time])

        life = surv.Gamma.from_params([self.shape, self.rate], f0=self.dead)
        kept = {"interval": self.age, "duration": lasting(self.replacing)}
        spec = {
            "reliability": life,
            "repairability": lasting(self.repair),
            "preventive": kept,
        }
        return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


@drawn(HOW)
def replaced_at_an_age(rng):
    """The failures and the replacements just before, at and just after the
    ages, where units often fail more than once within a step of them."""
    age = float(rng.integers(500, 9000))
    unit = FailingSoon(
        shape=float(rng.uniform(0.2, 0.5)),
        rate=float(10.0 ** rng.uniform(-2.5, 0.0)) / age,
        age=age,
        repair=float(rng.choice([0.0, 0.0, rng.uniform(1e-4, 0.01) * age])),
        replacing=float(rng.choice([0.0, 0.0, rng.uniform(1e-4, 0.01) * age])),
        dead=float(rng.choice([0.0, 0.0, rng.uniform(1e-3, 0.5)])),
    )
    each = age + unit.replacing
    soon = np.array([-1e-9, 1e-7, 1e-5, 1e-3, *rng.uniform(0.0, 0.02, 2)])
    if not unit.replacing:
        # (What falls at a time is not before it.)
        soon = np.append(soon, 0.0)
    t = age + np.unique(soon) * age
    t = np.concatenate([t, t + each])
    given = unit.diagram().expected_events
    before = t[t + unit.repair < 1.98 * age]
    yield Answer(
        "RepairableRBD.expected_events node_failures",
        lambda: given(before).node_failures["a"],
        np.array([unit.failed(x) for x in before]),
    )
    later = np.append(t[t > 1.5 * age], (t + each)[t > 1.5 * age])
    later = later[later < 2.98 * age]
    yield Answer(
        "RepairableRBD.expected_events node_preventive",
        lambda: given(later).node_preventive["a"],
        np.array([unit.replaced(x) for x in later]),
    )
    since = age * 10.0 ** rng.uniform(-6.0, -1.5, 6)
    # (Since those that failed at once were back, or so were those after them.)
    back = np.floor(since / unit.repair) * unit.repair if unit.repair else 0.0
    yield Answer(
        "RepairableRBD.failure_frequency",
        lambda: unit.diagram().failure_frequency(each + since),
        np.array(
            [unit.failing(each + x, y) for x, y in zip(since, since - back)]
        ),
    )


@drawn(HOW)
def back_from_a_repair(rng):
    """Just after those that failed as soon as they were put in are back, all
    at once as every repair takes the same time, from new and after an age:
    and after some that were dead on arrival then are back in turn."""
    age = float(rng.integers(500, 9000))
    unit = FailingSoon(
        shape=float(rng.uniform(0.2, 0.9)),
        rate=float(10.0 ** rng.uniform(-2.5, 0.0)) / age,
        age=age,
        repair=float(10.0 ** rng.uniform(-4.0, -2.0)) * age,
        replacing=float(rng.choice([0.0, rng.uniform(1e-5, 0.01) * age])),
        dead=float(rng.choice([0.0, rng.uniform(1e-3, 0.5)])),
    )
    since = unit.repair * 10.0 ** rng.uniform(-4.0, 0.0, 8)
    t = since + unit.repair * rng.integers(1, 9, 8)
    t[4:] += age + unit.replacing
    order = np.argsort(t)
    t, since = t[order], since[order]
    yield Answer(
        "RepairableRBD.failure_frequency",
        lambda: unit.diagram().failure_frequency(t),
        np.array([unit.failing(x, y) for x, y in zip(t, since)]),
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: unit.diagram().point_unavailability(t),
        np.array([unit.down(x) for x in t]),
    )


@drawn(HOW)
def down_by_an_age(rng):
    """The chance of being down soon after an age, soon after a replacement
    is over, and anywhere between the first and the second."""
    age = float(rng.integers(500, 9000))
    unit = FailingSoon(
        shape=float(rng.uniform(0.2, 0.9)),
        rate=float(10.0 ** rng.uniform(-2.5, 0.0)) / age,
        age=age,
        repair=float(10.0 ** rng.uniform(-4.0, -2.0)) * age,
        dead=float(rng.choice([0.0, 0.0, rng.uniform(1e-3, 0.5)])),
        replacing=float(rng.choice([0.0, rng.uniform(1e-5, 0.01) * age])),
    )
    soon = age + unit.repair * np.sort(rng.uniform(-1.0, 4.0, 6))
    other = age * np.sort(rng.uniform(1.0, 1.95, 6))
    after = 10.0 ** np.sort(rng.uniform(-6.0, -2.0, 4))
    for t in (soon, other, age * (1.0 + after) + unit.replacing):
        yield Answer(
            "RepairableRBD.point_unavailability",
            functools.partial(unit.diagram().point_unavailability, t),
            np.array([unit.down(x) for x in t]),
        )
