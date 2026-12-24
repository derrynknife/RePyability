"""Parts that are not repaired, and diagrams of them, described once and
worked out twice: ``Life.model()`` and ``Diagram.edges`` are what
RePyability is given, while a ``Life``'s own functions are its formulas
written out, and ``Counted`` counts every state of a diagram's parts.

Nothing here uses repyability but the standard's range. The sums only add
numbers that are not negative, so a small chance has as many right digits as
a large one.
"""

import functools
import math
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from typing import Any, Callable, Dict, List, Set, Tuple

import numpy as np
import surpyval as surv
from scipy import special
from scipy.optimize import brentq

from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.standard import within

#: The kinds of life drawn, each from its spread and mean.
KINDS = ("exponential", "weibull", "gamma", "lognormal", "mixture")
#: Gauss and Legendre's rule of 16 points, on -1 to 1.
NODES, HEIGHTS = np.polynomial.legendre.leggauss(16)


@dataclass(frozen=True)
class Life:
    """A life of a ``kind`` with its ``numbers``: an exponential's rate, a
    Weibull's scale and shape, a gamma's shape and rate, a lognormal's mean
    and spread of the log, or a mixture's ``(share, scale, shape)`` for each
    of its Weibull lives. It starts after ``offset``. ``at_once`` is the
    share dead on arrival and ``never`` the share that never fails."""

    kind: str
    numbers: Tuple[Any, ...]
    at_once: float = 0.0
    never: float = 0.0
    offset: float = 0.0

    def model(self):
        """The surpyval model of this life."""
        if self.kind == "mixture":
            return surv.MixtureModel.from_params(
                surv.Weibull,
                [[scale, shape] for _, scale, shape in self.numbers],
                [share for share, _, _ in self.numbers],
            )
        more = {}
        if self.at_once:
            more["f0"] = self.at_once
        if self.never:
            more["lfp_p"] = 1 - self.never
        if self.offset:
            more["gamma"] = self.offset
        named = {
            "exponential": surv.Exponential,
            "weibull": surv.Weibull,
            "gamma": surv.Gamma,
            "lognormal": surv.LogNormal,
        }[self.kind]
        return named.from_params(list(self.numbers), **more)

    def scaled(self, by: float) -> "Life":
        """This life with every time ``by`` times as long."""
        numbers = {
            "exponential": lambda rate: (rate / by,),
            "weibull": lambda scale, shape: (scale * by, shape),
            "gamma": lambda shape, rate: (shape, rate / by),
            "lognormal": lambda mean, spread: (mean + math.log(by), spread),
            "mixture": lambda *each: tuple((s, a * by, b) for s, a, b in each),
        }[self.kind](*self.numbers)
        return replace(self, numbers=numbers, offset=self.offset * by)

    def aged(self, age: float) -> "Aged":
        """What is left of it for one that has lasted to ``age``."""
        return Aged(self, age)

    def _plain(self, t):
        """The chances of lasting past ``t`` and of failing by it, and the
        density there, of a life with no shares and no offset."""
        if self.kind == "exponential":
            (rate,) = self.numbers
            left = np.exp(-rate * t)
            return left, -np.expm1(-rate * t), rate * left
        if self.kind == "weibull":
            scale, shape = self.numbers
            used = (t / scale) ** shape
            left = np.exp(-used)
            with np.errstate(divide="ignore", invalid="ignore"):
                density = np.where(t > 0, shape * used / t * left, 0.0)
            return left, -np.expm1(-used), density
        if self.kind == "gamma":
            shape, rate = self.numbers
            with np.errstate(divide="ignore", invalid="ignore"):
                density = np.where(
                    t > 0,
                    np.exp(
                        shape * np.log(rate * t)
                        - rate * t
                        - special.gammaln(shape)
                    )
                    / t,
                    0.0,
                )
            return (
                special.gammaincc(shape, rate * t),
                special.gammainc(shape, rate * t),
                density,
            )
        if self.kind == "lognormal":
            middle, spread = self.numbers
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (np.log(t) - middle) / spread
                density = np.where(
                    t > 0,
                    np.exp(-z * z / 2) / (spread * t * math.sqrt(2 * math.pi)),
                    0.0,
                )
            return special.ndtr(-z), special.ndtr(z), density
        each = [
            (share, Life("weibull", (scale, shape))._plain(t))
            for share, scale, shape in self.numbers
        ]
        return tuple(sum(s * part[i] for s, part in each) for i in range(3))

    def _at(self, t):
        t = np.asarray(t, float)
        since = np.maximum(t - self.offset, 0.0)
        return (t >= self.offset, *self._plain(since))

    @property
    def _rest(self) -> float:
        """The share that neither fails at once nor never does."""
        return 1 - self.at_once - self.never

    def lasts(self, t):
        """The chance of lasting past ``t``."""
        return self.never + self._rest * self._at(t)[1]

    def fails(self, t):
        """The chance of having failed by ``t``."""
        return self.at_once + self._rest * self._at(t)[2]

    def density(self, t):
        """The density of failing at ``t``, above 0."""
        begun, _, _, density = self._at(t)
        return self._rest * np.where(begun, density, 0.0)

    @property
    def mean(self) -> float:
        """The mean of those that fail, and not at once."""
        if self.kind == "exponential":
            return self.offset + 1 / self.numbers[0]
        if self.kind == "weibull":
            scale, shape = self.numbers
            return self.offset + scale * math.gamma(1 + 1 / shape)
        if self.kind == "gamma":
            return self.offset + self.numbers[0] / self.numbers[1]
        if self.kind == "lognormal":
            middle, spread = self.numbers
            return self.offset + math.exp(middle + spread**2 / 2)
        return sum(
            share * scale * math.gamma(1 + 1 / shape)
            for share, scale, shape in self.numbers
        )

    def ahead(self, t):
        """The area under the chance of lasting, from ``t`` on."""
        t = np.asarray(t, float)
        if self.never:
            return np.full(t.shape, math.inf)
        since = np.maximum(t - self.offset, 0.0)
        plain = replace(self, at_once=0.0, offset=0.0)
        before = np.maximum(self.offset - t, 0.0)
        return self._rest * (before + plain._ahead(since))

    def _ahead(self, t):
        if self.kind == "exponential":
            return self.lasts(t) / self.numbers[0]
        if self.kind == "weibull":
            scale, shape = self.numbers
            used = (t / scale) ** shape
            return self.mean * special.gammaincc(1 / shape, used)
        if self.kind == "gamma":
            shape, rate = self.numbers
            more = special.gammaincc(shape + 1, rate * t)
            return self.mean * more - t * self.lasts(t)
        if self.kind == "lognormal":
            middle, spread = self.numbers
            with np.errstate(divide="ignore"):
                z = (np.log(t) - middle) / spread
            return self.mean * special.ndtr(spread - z) - t * self.lasts(t)
        return sum(
            share * Life("weibull", (scale, shape))._ahead(t)
            for share, scale, shape in self.numbers
        )

    @property
    def bends(self) -> Set[float]:
        """When its failures can begin."""
        return {self.offset}

    @property
    def rushes(self) -> bool:
        """Whether its density has no bound as its failures begin."""
        first, then = self.density(
            self.offset + self.mean * np.array([1e-12, 1e-9])
        )
        return bool(first > 1.001 * then)

    @property
    def names(self) -> Tuple[str, ...]:
        """What surpyval calls the numbers that can be moved."""
        own = {
            "exponential": ("failure_rate",),
            "weibull": ("alpha", "beta"),
            "gamma": ("alpha", "beta"),
            "lognormal": ("mu", "sigma"),
            "mixture": (),
        }[self.kind]
        return (
            own + ("lfp_p",) * bool(self.never) + ("f0",) * bool(self.at_once)
        )

    def moved(self, name: str, value) -> "Life":
        """This life with one of its ``names`` set to ``value``."""
        if name == "lfp_p":
            return replace(self, never=1 - value)
        if name == "f0":
            return replace(self, at_once=value)
        numbers = list(self.numbers)
        numbers[self.names.index(name)] = value
        return replace(self, numbers=tuple(numbers))

    def number(self, name: str) -> float:
        """The value of one of its ``names``."""
        if name == "lfp_p":
            return 1 - self.never
        if name == "f0":
            return self.at_once
        return self.numbers[self.names.index(name)]

    def precisely(self, t):
        """The chance of lasting past ``t``, in mpmath's precision."""
        since = max(mpmath.mpf(t) - self.offset, mpmath.mpf(0))
        if since == 0:
            plain = mpmath.mpf(1)
        elif self.kind == "exponential":
            plain = mpmath.exp(-self.numbers[0] * since)
        elif self.kind == "weibull":
            scale, shape = self.numbers
            plain = mpmath.exp(-((since / scale) ** shape))
        elif self.kind == "gamma":
            shape, rate = self.numbers
            plain = mpmath.gammainc(shape, rate * since, regularized=True)
        elif self.kind == "lognormal":
            middle, spread = self.numbers
            plain = mpmath.ncdf((middle - mpmath.log(since)) / spread)
        else:
            plain = mpmath.fsum(
                mpmath.exp(-((since / scale) ** shape)) * share
                for share, scale, shape in self.numbers
            )
        at_once, never = mpmath.mpf(self.at_once), mpmath.mpf(self.never)
        return never + (1 - at_once - never) * plain

    def slope(self, name: str, t) -> np.ndarray:
        """How fast the chance of lasting past each ``t`` rises as the
        number ``name`` does: a central difference in 100-digit
        arithmetic."""
        with mpmath.workdps(100):
            value = mpmath.mpf(self.number(name))
            step = value * mpmath.mpf(10) ** -20
            up, down = (self.moved(name, value + s) for s in (step, -step))
            return np.array(
                [
                    float((up.precisely(x) - down.precisely(x)) / (2 * step))
                    for x in np.atleast_1d(t)
                ]
            )


@dataclass(frozen=True)
class Aged:
    """What is left of a ``life`` that has lasted to ``age``: it has a
    ``Life``'s functions, of the time from then on."""

    life: Life
    age: float

    @property
    def _rare(self) -> bool:
        """Whether so few get to the age that a float hardly holds how
        few."""
        return bool(self.life.lasts(self.age) < 1e-290)

    def _left(self, t):
        """The chances of lasting ``t`` more and of not, in 50-digit
        arithmetic: one of an age that none reaches has failed."""
        with mpmath.workdps(50):
            alive = self.life.precisely(self.age) or mpmath.inf
            share = [
                self.life.precisely(mpmath.mpf(self.age) + float(s)) / alive
                for s in np.ravel(t)
            ]
            both = [[float(p) for p in share], [float(1 - p) for p in share]]
        return tuple(np.reshape(each, np.shape(t)) for each in both)

    def lasts(self, t):
        if self._rare:
            return self._left(t)[0]
        return self.life.lasts(self.age + t) / self.life.lasts(self.age)

    def fails(self, t):
        if self._rare:
            return self._left(t)[1]
        # By whichever changes the more for its size.
        t = np.asarray(t, float)
        _, left, gone, _ = self.life._at(self.age)
        _, still, by_then, _ = self.life._at(self.age + t)
        lost = np.where(by_then < 0.5, by_then - gone, left - still)
        lost = self.life._rest * lost
        # Soon after, by its density, as the two hardly differ.
        soon = self.age + t[..., None] / 2 * (1 + NODES)
        close = self.life.density(soon) @ HEIGHTS * t / 2
        near = (t < 0.1 * (self.age - self.life.offset)) & (still > left / 3)
        here = self.life.lasts(self.age)
        return np.where(near, close, lost) / here if here else np.ones(t.shape)

    def density(self, t):
        if self._rare:
            with mpmath.workdps(50):
                alive = self.life.precisely(self.age) or mpmath.inf
                falls = [
                    mpmath.diff(self.life.precisely, self.age + float(s))
                    for s in np.ravel(t)
                ]
                found = [-float(fall / alive) for fall in falls]
            return np.reshape(found, np.shape(t))
        return self.life.density(self.age + t) / self.life.lasts(self.age)

    @property
    def never(self) -> float:
        return self.life.never / float(self.life.lasts(self.age))

    @property
    def bends(self) -> Set[float]:
        return {max(0.0, self.life.offset - self.age)}

    @property
    def mean(self) -> float:
        """The mean of the life it is what is left of."""
        return self.life.mean


@dataclass(frozen=True)
class Failed:
    """A part that has failed, as a life."""

    never: float = 0.0
    mean: float = 0.0
    bends: Tuple[float, ...] = ()

    def lasts(self, t):
        return np.zeros(np.shape(t))

    def fails(self, t):
        return np.ones(np.shape(t))

    def density(self, t):
        return np.zeros(np.shape(t))


@dataclass(frozen=True)
class Works:
    """A part that works whatever happens, as a life."""

    never: float = 1.0
    mean: float = 0.0
    bends: Tuple[float, ...] = ()

    def lasts(self, t):
        return np.ones(np.shape(t))

    def fails(self, t):
        return np.zeros(np.shape(t))

    def density(self, t):
        return np.zeros(np.shape(t))


@dataclass(frozen=True)
class Recorded:
    """A life known by the ``ages`` at which some units failed, in order:
    the share of them that had by each, in steps."""

    ages: Tuple[float, ...]
    never: float = 0.0

    def model(self):
        """The surpyval fit of this life."""
        return surv.KaplanMeier.fit(list(self.ages))

    def lasts(self, t):
        return 1 - self.fails(t)

    def fails(self, t):
        return np.searchsorted(self.ages, t, side="right") / len(self.ages)

    @property
    def mean(self) -> float:
        return sum(self.ages) / len(self.ages)

    @property
    def bends(self) -> Set[float]:
        return {0.0, *self.ages}


def a_life(rng, mean=None, plain=False) -> Life:
    """A life drawn from the whole range: of any kind, its spread from 0.1
    to 3 and its mean about 1,000. Unless ``plain``, now and then some are
    dead on arrival, some never fail, or none fails before an offset."""
    if mean is None:
        mean = 1000 * math.exp(rng.uniform(-1, 1))
    kind = str(rng.choice(KINDS))
    spread = within(rng, "spread of a life")
    if kind == "exponential":
        numbers, spread = (1 / mean,), 1.0
    elif kind == "weibull":
        shape = weibull_shape(spread)
        numbers = (mean / math.gamma(1 + 1 / shape), shape)
    elif kind == "gamma":
        numbers = (spread**-2, spread**-2 / mean)
    elif kind == "lognormal":
        square = math.log1p(spread**2)
        numbers = (math.log(mean) - square / 2, math.sqrt(square))
    else:
        return a_mixture(rng, mean)
    more = {} if plain else some_shares(rng)
    if not plain and 0.11 < spread < 1.5 and rng.random() < 0.15:
        # Not so late that what is left spreads less than the range does.
        more["offset"] = mean * rng.uniform(0, min(1, spread / 0.1 - 1))
    return Life(kind, numbers, **more)


def some_shares(rng) -> Dict[str, float]:
    """Now and then a share dead on arrival, one that never fails, or both:
    any in the range, but that some are left to fail."""
    found = {
        name: within(rng, said)
        for name, said in (
            ("at_once", "share dead on arrival"),
            ("never", "share that never fails"),
        )
        if rng.random() < 0.2
    }
    return found if sum(found.values()) < 0.99 else some_shares(rng)


@functools.lru_cache(maxsize=None)
def weibull_shape(spread: float) -> float:
    """The shape of a Weibull life of the ``spread``."""
    return brentq(lambda b: _spread([(1.0, 1.0, b)]) - spread, 0.3, 20.0)


def a_mixture(rng, mean) -> Life:
    """Two Weibull lives by chance, early failures and wear, say."""
    share = rng.uniform(0.02, 0.98)
    shapes = [weibull_shape(within(rng, "spread of a life")) for _ in range(2)]
    first = math.exp(rng.uniform(math.log(0.05), math.log(5.0)))
    means = np.array([first, 1.0]) * mean / (share * first + 1 - share)
    numbers = tuple(
        (float(s), m / math.gamma(1 + 1 / shape), float(shape))
        for s, m, shape in zip((share, 1 - share), means, shapes)
    )
    if not 0.1 <= _spread(numbers) <= 3.0:
        return a_mixture(rng, mean)
    return Life("mixture", numbers)


def _spread(weibulls) -> float:
    """The standard deviation over the mean of Weibull lives by chance."""
    mean = sum(p * a * math.gamma(1 + 1 / b) for p, a, b in weibulls)
    square = sum(p * a * a * math.gamma(1 + 2 / b) for p, a, b in weibulls)
    return math.sqrt(square / mean**2 - 1)


def drawn_times(rng, longest, count=6, first=0.0, last=100.0) -> np.ndarray:
    """Times from ``first`` to ``last`` of the longest mean life: from very
    soon if from 0, and now and then the two ends themselves."""
    few = rng.uniform(math.log(first or 1e-4), math.log(last), count)
    few = np.sort(np.exp(few))
    ends = rng.random(2) < 0.2
    few[0] = first if ends[0] else few[0]
    few[-1] = last if ends[1] else few[-1]
    return longest * few


def slopes_beside(slopes, value) -> np.ndarray:
    """What ``slopes`` are measured by, each for a change in proportion to
    its number: by itself, or by a hundredth of the ``value`` it is a slope
    of where that is more (the smaller of working and failed, for a chance),
    as the page on accuracy says."""
    return np.maximum(np.abs(slopes), 0.01 * np.abs(value))


@dataclass
class Diagram:
    """A diagram from ``"s"`` to ``"t"``: its ``edges``, its ``votes``
    (``{junction: k}``, junctions that need ``k`` of the branches into them),
    and the names of its ``parts``. ``same`` names the part that a second
    drawing of it is, ``{"c again": "c"}``. ``whole`` is how one without a
    bridge is put together: a part's name, or ``(k, branches)``, ``k`` of
    which have to work, each put together so too."""

    parts: List[str]
    edges: List[Tuple[str, str]] = field(default_factory=list)
    votes: Dict[str, int] = field(default_factory=dict)
    same: Dict[str, str] = field(default_factory=dict)
    whole: Any = None

    def works(self, up) -> bool:
        """Whether it works with the parts ``up`` working."""
        return "t" in self.passing(up)

    def passing(self, up) -> Set[str]:
        """What is reached and works, with the parts ``up`` working."""
        into: Dict[str, List[str]] = {}
        for a, b in self.edges:
            into.setdefault(b, []).append(a)
        known: Dict[str, bool] = {"s": True}

        def passes(node) -> bool:
            if node not in known:
                part = self.same.get(node, node)
                known[node] = (part not in self.parts or part in up) and sum(
                    map(passes, into.get(node, ()))
                ) >= self.votes.get(node, 1)
            return known[node]

        return {node for node in (*into, "s") if passes(node)}


def most_through(diagram: Diagram, levels: Dict[str, float]) -> float:
    """The most that can flow through ``diagram`` with each part carrying
    its level in ``levels``, 0 once it has failed: the least that a set of
    parts between the input and the output carries. A junction that needs
    ``k`` of its branches passes nothing with fewer."""
    up = [part for part, level in levels.items() if level]
    if not diagram.works(up):
        return 0.0
    # The junctions with enough branches pass whatever reaches any of them.
    open_ = diagram.passing(up)
    drawn = Diagram(
        diagram.parts,
        [(a, b) for a, b in diagram.edges if a in open_ and b in open_],
        same=diagram.same,
    )
    return min(
        math.fsum(levels[part] for part in cut)
        for count in range(1, len(up) + 1)
        for cut in combinations(up, count)
        if not drawn.works({*up} - {*cut})
    )


def a_diagram(rng, count, again=0, bridges=True) -> Diagram:
    """A diagram of ``count`` parts: some in series, some in parallel, voted
    or (with ``bridges``) in a bridge, one within another; and ``again`` of
    them drawn in a second place too."""
    names = [f"p{i + 1}" for i in range(count + again)]
    drawn = Diagram([str(name) for name in rng.permutation(names)[again:]])
    drawn.same = {
        name: str(rng.choice(drawn.parts))
        for name in names
        if name not in drawn.parts
    }

    def joined(before, after):
        drawn.edges.extend((a, b) for a in before for b in after)

    def junction(before, k=1):
        name = f"v{len(drawn.votes) + 1}"
        drawn.votes[name] = k
        joined(before, [name])
        return [name]

    def of(some):
        """The nodes that a diagram of ``some`` parts starts and ends at,
        and how it is put together."""
        if len(some) == 1:
            return some, some, str(some[0])
        kinds = ["series", "parallel"]
        kinds += ["vote"] * (len(some) > 2)
        kinds += ["bridge"] * (bridges and len(some) > 4)
        kind = rng.choice(kinds)
        branches = 5 if kind == "bridge" else None
        if branches is None:
            fewest = 3 if kind == "vote" else 2
            branches = int(rng.integers(fewest, min(len(some), 4) + 1))
        cuts = rng.choice(np.arange(1, len(some)), branches - 1, replace=False)
        each = [of(list(b)) for b in np.split(np.array(some), np.sort(cuts))]
        within = [whole for *_, whole in each]
        each = [(into, out) for into, out, _ in each]
        if kind == "series":
            for (_, out), (into, _) in zip(each, each[1:]):
                joined(out, into)
            return each[0][0], each[-1][1], (branches, within)
        starts = [node for into, _ in each for node in into]
        ends = [node for _, out in each for node in out]
        if kind == "parallel":
            return starts, ends, (1, within)
        if kind == "vote":
            # A branch that ends in several parts counts as one.
            ends = [
                out[0] if len(out) == 1 else junction(out)[0]
                for _, out in each
            ]
            k = int(rng.integers(2, branches))
            return starts, junction(ends, k), (k, within)
        (a, a_), (b, b_), (c, c_), (d, d_), (e, e_) = each
        joined(a_ + b_, c)
        joined(a_ + c_, d)
        joined(b_ + c_, e)
        return a + b, d_ + e_, None

    starts, ends, whole = of(names)
    drawn.whole = None if bridges else whole
    joined(["s"], [str(n) for n in starts])
    joined([str(n) for n in ends], ["t"])
    drawn.edges = [(str(a), str(b)) for a, b in drawn.edges]
    return drawn


class Counted:
    """Every state of a system's ``parts``: which of them are up in each
    (``up``, a row a state), and whether the system works (``works``)."""

    def __init__(self, parts, works: Callable[[frozenset], bool]):
        self.parts = list(parts)
        self.up = np.array(
            list(product((True, False), repeat=len(self.parts)))
        )
        self.works = np.array(
            [
                works(frozenset(p for p, on in zip(self.parts, row) if on))
                for row in self.up
            ]
        )
        self.at = {tuple(row): i for i, row in enumerate(self.up)}

    def failing(self, part) -> np.ndarray:
        """The place of each state with ``part`` down instead."""
        there = self.up.copy()
        there[:, self.parts.index(part)] = False
        return np.array([self.at[tuple(row)] for row in there])

    def weights(self, p, q, group=(), failed=None) -> np.ndarray:
        """The chance of each state, a row each, from each part's of working
        ``p[part]`` and of having failed ``q[part]``, apart from the rest;
        but for a ``group`` of parts that ``failed`` gives the chance of
        each set of having failed."""
        found = []
        for row in self.up:
            out = frozenset(p for p, on in zip(self.parts, row) if not on)
            chance = failed.get(out & {*group}, 0.0) if group else 1.0
            for part in {*self.parts} - {*group}:
                chance = chance * (q if part in out else p)[part]
            found.append(chance)
        return np.array(np.broadcast_arrays(*found))

    def chances(self, p, q):
        """The chances that the system works and that it has failed."""
        weights = self.weights(p, q)
        return weights[self.works].sum(0), weights[~self.works].sum(0)

    def critical(self, part) -> np.ndarray:
        """The states with ``part`` up in which the system works only
        because it is."""
        up = self.up[:, self.parts.index(part)]
        return up & self.works & ~self.works[self.failing(part)]

    def birnbaum(self, p, q) -> Dict[str, np.ndarray]:
        """The chance that the others leave the system up to each part."""
        found = {}
        for part in self.parts:
            sure = {**p, part: np.ones_like(np.asarray(p[part], float))}
            found[part] = self.weights(sure, q)[self.critical(part)].sum(0)
        return found

    @property
    def cuts(self) -> List[frozenset]:
        """The smallest sets of parts whose failing fails the system."""
        return self._least(~self.works, ~self.up)

    @property
    def paths(self) -> List[frozenset]:
        """The smallest sets of parts whose working keeps it working."""
        return self._least(self.works, self.up)

    def _least(self, holds, members) -> List[frozenset]:
        sets = {
            frozenset(p for p, on in zip(self.parts, row) if on)
            for row in members[holds]
        }
        return [s for s in sets if not any(other < s for other in sets)]


def together(causes) -> Dict[frozenset, Any]:
    """The chance of each set of parts having failed, by causes that strike
    each on its own: ``(the parts it fails, chance it has not struck by
    then, chance it has)``."""
    found: Dict[frozenset, Any] = {frozenset(): 1.0}
    for fails, p, q in causes:
        after: Dict[frozenset, Any] = {}
        for failed, chance in found.items():
            for now, share in (failed, p), (failed | fails, q):
                after[now] = after.get(now, 0.0) + chance * share
        found = after
    return found


def shared_shares(kind, numbers, size) -> List[float]:
    """The share of a member's failures that each cause of 1, 2, ... of a
    group's ``size`` members has: the beta factor, the multiple Greek
    letters (``"mgl"``), or the alpha factors of staggered tests
    (``"alpha"``) or of tests all at once (``"alpha at once"``)."""
    if kind in ("beta", "mgl"):
        # A letter is the chance that a cause of so many takes one more.
        letters = [1.0, *numbers] + [1.0] * (size - 1 - len(numbers)) + [0.0]
        taken = [
            math.prod(letters[:k]) * (1 - letters[k])
            for k in range(1, size + 1)
        ]
    else:
        each = [
            alpha * (k if kind == "alpha at once" else 1)
            for k, alpha in enumerate(numbers, 1)
        ]
        taken = [share / sum(each) for share in each]
    return [t / math.comb(size - 1, k) for k, t in enumerate(taken)]


def log_of(p, q):
    """The log of a chance ``p``, from it or from the rest ``q``, whichever
    is the smaller."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.real(q) < 0.5, np.log1p(-q), np.log(p))


def by_shared_cause(members, shares, p, q, how) -> Dict[frozenset, Any]:
    """The chance of each set of alike ``members`` having failed, each with
    a chance ``p`` of working and ``q`` of having failed that its causes
    share out: its rate of failing (``how`` is ``"rate"``), or its chance of
    it, to causes that strike each on its own (``"independent"``) or to one
    shared cause at most (``"exclusive"``)."""
    sets = [
        (frozenset(some), shares[k - 1])
        for k in range(1, len(members) + 1)
        for some in combinations(members, k)
        if shares[k - 1]
    ]
    if how == "rate":
        # (Long after none is left, still a number: times a share of 0.)
        whole = np.nan_to_num(log_of(p, q), nan=-1e300, neginf=-1e300)
        return together(
            (some, np.exp(share * whole), -np.expm1(share * whole))
            for some, share in sets
        )
    if how == "independent":
        return together((some, 1 - c * q, c * q) for some, c in sets)
    alone = together((s, 1 - c * q, c * q) for s, c in sets if len(s) == 1)
    shared = [(some, c * q) for some, c in sets if len(some) > 1]
    found = {
        failed: chance * (1 - sum(c for _, c in shared))
        for failed, chance in alone.items()
    }
    for some, c in shared:
        for failed, chance in alone.items():
            now = failed | some
            found[now] = found.get(now, 0.0) + chance * c
    return found


def shares(each: float) -> Tuple[np.ndarray, np.ndarray]:
    """Points of ``(0, 1)`` and what each stands for (rows, one for each of
    their cells): Gauss and Legendre's in cells ``each`` long in the
    logarithm, and longer far below 1."""
    below = [*np.arange(0.0, 32.0, each)]
    while below[-1] < 280.0:
        below.append(below[-1] * (1 + each / 4))
    edges = -np.array(below[::-1])
    half = np.diff(edges) / 2
    points = np.exp((edges[:-1] + half)[:, None] + half[:, None] * NODES)
    return points, half[:, None] * HEIGHTS * points


def area(f, marks, ends=False, tolerance=1e-9):
    """The integral of ``f`` (of an array of times, its values a row for
    each) from the first of ``marks`` to the last, which start its pieces.

    Each piece is split evenly in the logarithm of the time since its
    start (and more widely far below its length), so that a density with
    no limit there is followed, and the whole is worked out by Gauss and
    Legendre's rule with more and more points until two answers agree.
    With ``ends`` a piece's second half is split so towards its end."""
    marks = np.unique(np.asarray(marks, float))
    pieces = [(a, b - a) for a, b in zip(marks[:-1], marks[1:])]
    if ends:
        pieces = [(x, w / 2) for x, w in pieces] + [
            (x + w, -w / 2) for x, w in pieces
        ]

    def total(each: float):
        since, weight = (x.ravel() for x in shares(each))
        found = 0.0
        for x, width in pieces:
            values = np.asarray(f(x + width * since))
            found = found + (values.T * weight).T.sum(0) * abs(width)
        return found

    before = total(1.0)
    for each in (0.5, 0.25, 0.125, 0.0625, 0.03125):
        after = total(each)
        # Those that are next to nothing beside the others are left at that.
        most = np.max(np.abs(after))
        near = tolerance * np.maximum(np.abs(after), 1e-6 * most) + 1e-290
        if np.all(np.abs(after - before) <= near):
            return after
        before = after
    raise ArithmeticError("The right answer's integral did not settle.")


def _scale(life) -> float:
    """A life's mean, or the longest of those of a system's parts."""
    return life.longest if isinstance(life, System) else life.mean


def pieces(*lives) -> List[float]:
    """The times that ``lives`` are smooth between: from 0, where the
    failures of each can begin, and to when all but 1e-18 have been."""
    end = max(_scale(life) for life in lives) or 1.0
    while any(
        life.lasts(end) - life.never > 1e-18 + 1e-15 * life.never
        for life in lives
    ):
        end *= 2
    return sorted({0.0, *(at for life in lives for at in life.bends), end})


class System:
    """A ``diagram`` and the lives of its parts, worked out by counting:
    each life is a ``Life``, or has its functions."""

    def __init__(self, diagram: Diagram, lives: Dict[str, Any], counted=None):
        self.diagram, self.lives = diagram, lives
        self.parts = diagram.parts
        self.counted = counted or Counted(diagram.parts, diagram.works)
        self.longest = max(_scale(life) for life in lives.values())

    def at(self, t) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Each part's chances of working at ``t`` and of having failed."""
        p = {part: life.lasts(t) for part, life in self.lives.items()}
        return p, {part: life.fails(t) for part, life in self.lives.items()}

    def works(self, t):
        return self.counted.chances(*self.at(t))[0]

    def fails(self, t):
        return self.counted.chances(*self.at(t))[1]

    # So that a system can be a part of another, as its life.
    lasts = works

    def density(self, t):
        """The density of its failing at ``t``."""
        return sum(self.rates(t).values())

    def rates(self, t) -> Dict[str, np.ndarray]:
        """The density with which each part's failing fails the system."""
        critical = self.counted.birnbaum(*self.at(t))
        return {p: critical[p] * self.lives[p].density(t) for p in self.parts}

    @property
    def never(self) -> float:
        """The chance that it never fails."""
        p = {part: np.array(life.never) for part, life in self.lives.items()}
        return float(self.counted.chances(p, {n: 1 - p[n] for n in p})[0])

    @property
    def pieces(self) -> List[float]:
        """The times its reliability is smooth between."""
        return pieces(*self.lives.values())

    @property
    def bends(self) -> Set[float]:
        """The times at which the failures of some part can begin."""
        return {at for life in self.lives.values() for at in life.bends}

    @property
    def begins(self) -> np.ndarray:
        """The times above 0 at which the failures of some part begin, each
        with a density that has a bound."""
        rushed = {
            at
            for life in self.lives.values()
            if life.rushes
            for at in life.bends
        }
        return np.array(sorted(self.bends - rushed - {0.0}))

    @functools.cached_property
    def mean(self) -> float:
        """The mean life."""
        return math.inf if self.never else area(self.works, self.pieces)

    def failed_by(self, share) -> float:
        """The time by which a ``share`` have failed."""
        return when(self.fails, share)


def rising(system, weights, t) -> np.ndarray:
    """How fast the chance that a ``system`` has failed rises at ``t``, the
    chance of each state of its parts being ``weights`` of their chances:
    by a step along i in each part's, of its own density."""
    p, q = system.at(t)
    step = {n: 1e-30j * life.density(t) for n, life in system.lives.items()}
    moved = weights(
        {n: p[n] - step[n] for n in p}, {n: q[n] + step[n] for n in q}
    )
    return moved[~system.counted.works].sum(0).imag / 1e-30


def when(f, target, low=1e-30, high=1e30) -> float:
    """The time at which ``f``, which rises, reaches ``target``: by halving
    the logarithm of the time."""
    low, high = math.log(low), math.log(high)
    for _ in range(60):
        middle = (low + high) / 2
        if f(math.exp(middle)) < target:
            low = middle
        else:
            high = middle
    return math.exp((low + high) / 2)
