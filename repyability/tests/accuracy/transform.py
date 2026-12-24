"""Right answers for a repaired unit whose life and repair have any shape.

A unit put into service as new, repaired as new after each failure, has
values over time whose Laplace transforms are closed forms of its life's
and its repair's: with ``f`` and ``g`` the transforms of the two, its
probability of being down is ``f (1 - g) / (s (1 - f g))`` and its expected
failures are ``f / (s (1 - f g))``. The transforms ``f`` and ``g`` are
integrals over the densities, by quadrature, and the values are turned
back into functions of time by the Euler method (J. Abate and W. Whitt,
"Numerical inversion of Laplace transforms of probability distributions",
ORSA Journal on Computing 7(1), 1995, pages 36 to 43).
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

_POINTS, _WEIGHTS = np.polynomial.legendre.leggauss(12)

#: While the first unit's chance of having failed is below this, what
#: follows its first failure is left out: it is no larger a share.
SOON = 1e-6


class Inversion:
    """Transforms turned back into functions of time at ``times``
    (positive), where these are smooth. ``a`` sets the two
    errors: about ``exp(-a)`` of what the function is at three
    times the time, and ``exp(a / 2)`` times the rounding of its mean up to
    then. The first ``terms`` are summed as they are, and the ``AVERAGED``
    after them by Euler's binomial weights."""

    AVERAGED = 14

    def __init__(self, times, a: float, terms: int):
        self.t = np.asarray(times, dtype=float)[:, None]
        self.a, self.terms = a, terms
        k = np.arange(terms + self.AVERAGED + 1)
        #: Where the transforms are needed: a row for each time.
        self.s = (self.a + 2j * np.pi * k) / (2 * self.t)
        #: The longest piece of time over which its fastest wave turns no
        #: more than Gauss's points follow, and the time past which a
        #: transform has no more to add.
        self.follows = 8 / float(np.abs(self.s.imag).max())
        self.until = 80 * float(self.t.max()) / self.a

    def transform(self, x, chance) -> np.ndarray:
        """``E[exp(-s X)]`` at each ``s``, of an ``X`` that is each of ``x``
        with its ``chance``."""
        each = chance * np.exp(-self.a * x / (2 * self.t)) + 0j
        turn = np.exp(-1j * np.pi * x / self.t)
        out = np.empty(self.s.shape, dtype=complex)
        for k in range(out.shape[1]):
            out[:, k] = each.sum(axis=1)
            each *= turn
        return out

    def rest(self, x, chance) -> np.ndarray:
        """``1 - E[exp(-s X)]``, with its digits kept where it is small."""
        damped = np.exp(-self.a * x / (2 * self.t)) * chance
        out = np.empty(self.s.shape, dtype=complex)
        out[:] = (-np.expm1(-self.a * x / (2 * self.t)) @ chance)[:, None]
        for k in range(out.shape[1]):
            half = 0.5 * np.pi * k * x / self.t
            sin = np.sin(half)
            out[:, k] += 2 * (damped * sin**2).sum(axis=1)
            out[:, k] += 2j * (damped * sin * np.cos(half)).sum(axis=1)
        return out

    def back(self, transform) -> np.ndarray:
        """The function, at each time, with the ``transform`` given at
        ``s``."""
        sign = (-1.0) ** np.arange(transform.shape[1])
        sign[0] = 0.5
        partial = np.cumsum(sign * transform.real, axis=1)[:, self.terms :]
        m = self.AVERAGED
        share = np.array([math.comb(m, j) / 2.0**m for j in range(m + 1)])
        return (partial @ share) * np.exp(self.a / 2) / self.t[:, 0]


def agreed(one, other, rtol: float) -> np.ndarray:
    """The values ``one``, but not a number where ``other`` is further from
    it than ``rtol`` of itself."""
    one = np.array(one, dtype=float)
    one[np.abs(one - other) > rtol * np.abs(one)] = np.nan
    return one


@dataclass(frozen=True)
class Shape:
    """A time of any shape: ``law``, a frozen scipy distribution, from
    ``offset`` on, of the units that are neither dead on arrival (the share
    ``at_once``) nor never fail (the share ``never``)."""

    law: Any
    offset: float = 0.0
    at_once: float = 0.0
    never: float = 0.0

    @property
    def mean(self) -> float:
        """The mean, of units that all end."""
        return (1 - self.at_once) * (self.offset + float(self.law.mean()))

    def wait(self, age: float = 0.0) -> float:
        """How long one of ``age`` is sure to last yet: what is left of the
        offset."""
        return max(self.offset - age, 0.0)

    def points(self, age: float = 0.0, inversion=None):
        """The time left at ``age``, past its ``wait``, as points and the
        chance of each: Gauss points on even steps of its logarithm, and
        what little ends before the first of them there; no steps, with an
        ``inversion``, longer than it ``follows`` while it needs them. A new
        one dead on arrival has none left, and one that never fails is in
        no point."""
        start = max(age - self.offset, 0.0)
        left = float(self.law.sf(start))
        high = float(self.law.isf(1e-16 * left)) - start
        low = 1e-12 * high
        if not start:
            low = max(low, float(self.law.ppf(1e-15)))
        edges = np.linspace(
            math.log(low), math.log(high), 2 + int(10 * math.log(high / low))
        )
        if inversion is not None:
            wide = np.diff(np.exp(edges)) > inversion.follows
            begin = math.exp(edges[:-1][wide][0]) if wide.any() else high
            even = np.arange(begin, inversion.until, inversion.follows)
            even = np.log(even[(even > low) & (even < high)])
            edges = np.unique(np.r_[edges, even])
        half = 0.5 * np.diff(edges)[:, None]
        x = np.exp(edges[:-1, None] + half + half * _POINTS)
        chance = half * _WEIGHTS * x * self.law.pdf(start + x) / left
        before = (self.law.cdf(start + low) - self.law.cdf(start)) / left
        points = np.r_[0.0, low, x.ravel()]
        chances = np.r_[0.0, before, chance.ravel()]
        assert abs(chances.sum() - 1) < 1e-9, chances.sum()
        ends = 1 - self.at_once - self.never
        if not age:
            chances *= ends
            chances[0] = self.at_once
        else:
            # Known to have lived so far: not dead on arrival, and the more
            # likely to be one that never fails.
            chances *= ends * left / (ends * left + self.never)
        return points, chances


@dataclass(frozen=True)
class Repaired:
    """A unit of a ``life`` and a ``repair`` (None: in no time), at
    ``age`` when the clock starts."""

    life: Shape
    repair: Any = None
    age: float = 0.0

    def values(self, times, other: bool = False):
        """At each time: the probability of being down, the failures per
        unit time (but those at 0), the expected failures so far and the
        downtime so far.

        Nothing happens in the first unit's ``wait``, unless it is dead on
        arrival, so the times are taken from its end: the values are smooth
        from there, as the inversion needs. While hardly any have failed, a
        second failure is left out, as the inversion loses the digits of so
        small a value.
        ``other`` works them out with other settings of the inversion:
        where the two do not agree, a value cannot be said here (see
        ``agreed``)."""
        t = np.asarray(times, dtype=float) - self._idle
        out = np.zeros((4, len(t)))
        failed = self._failed(t)
        # (An old one may be followed by new ones that fail far sooner.)
        new = Repaired(self.life)._failed(np.asarray(times, dtype=float))
        for i in np.flatnonzero((t > 0) & (failed <= SOON)):
            out[:, i] = np.nan
            if not self.age or new[i] <= SOON:
                out[:, i] = self._early(t[i], failed[i])
        # A value that still rises steeply needs the larger a, and one that
        # has fallen the smaller; one far on needs more terms, for the
        # waves of the lives before it.
        far = t > 3 * self.life.mean
        for which, a, terms in (
            ((failed > SOON) & (failed < 0.5) & ~far, 28.0, 40),
            ((failed >= 0.5) & ~far, 18.0, 40),
            ((failed > SOON) & far, 18.0, 160),
        ):
            if not which.any():
                continue
            if other:
                a, terms = 24.0, terms * 5 // 4
            # (Those of about one time together: they share their points.)
            near = np.floor(4 * np.log2(np.where(which, t, 1.0)))
            for each in np.unique(near[which]):
                those = which & (near == each)
                out[:, those] = self._inverted(Inversion(t[those], a, terms))
        return out

    def _inverted(self, inversion: Inversion):
        """The ``values`` at an inversion's times."""
        s = inversion.s
        first = self._ending(inversion, self.age, self._idle)
        again = self._ending(inversion, 0.0, 0.0)
        lasts = 0.0 * s
        if self.repair:
            lasts = inversion.rest(*self.repair.points(0.0, inversion))
        rate = first / (1 - again * (1 - lasts))  # the failures' density
        down = rate * lasts / s
        return np.array(
            [inversion.back(f) for f in (down, rate, rate / s, down / s)]
        )

    @property
    def _idle(self) -> float:
        """The time from the start in which nothing can happen."""
        dead = self.life.at_once and not self.age
        return 0.0 if dead else self.life.wait(self.age)

    def _ending(self, inversion: Inversion, age: float, idle: float):
        """The transform of what is left, past the time ``idle``, of a unit
        of ``age``: at once if it is dead on arrival, else after its wait."""
        x, chance = self.life.points(age, inversion)
        dead, chance[0] = chance[0], 0.0
        wait = np.exp(-inversion.s * (self.life.wait(age) - idle))
        return dead + wait * inversion.transform(x, chance)

    def _start(self):
        """The first unit's age past its offset, and the chance that it
        fails at all over that of having lived to there."""
        start = max(self.age - self.life.offset, 0.0)
        left = float(self.life.law.sf(start))
        ends = 1 - self.life.at_once - self.life.never
        return start, ends / (ends * left + self.life.never)

    def _failed(self, t):
        """The first unit's chance of having failed by each ``t``."""
        start, share = self._start()
        law = self.life.law
        past = np.maximum(t + self._idle - self.life.wait(self.age), 0.0)
        failed = share * (law.cdf(start + past) - law.cdf(start))
        return np.where(
            t > 0, failed + (0 if self.age else self.life.at_once), 0
        )

    def _early(self, t, failed):
        """The ``values`` at a time ``t`` while its first failure is all
        that can have happened: integrals over when that was, and what is
        dead on arrival."""
        start, share = self._start()
        edges = np.linspace(math.log(1e-13 * t), math.log(0.5 * t), 60)
        half = 0.5 * np.diff(edges)[:, None]
        near = np.exp(edges[:-1, None] + half + half * _POINTS).ravel()
        weight = (half * _WEIGHTS).ravel() * near
        ago = np.r_[near, t - near]  # how long ago it failed
        rate = share * self.life.law.pdf(start + t - ago)
        rate_now = share * self.life.law.pdf(start + t)
        if not self.repair:
            return 0.0, rate_now, failed, 0.0
        x, chance = self.repair.points()
        down = (1 - self.repair.at_once) * self.repair.law.sf(ago)
        lasted = np.minimum(ago[:, None], x[None, :]) @ chance
        weight = np.r_[weight, weight] * rate
        # And those that failed at 0.
        dead = 0.0 if self.age else self.life.at_once
        still = dead * (1 - self.repair.at_once) * self.repair.law.sf(t)
        spent = dead * (np.minimum(t, x) @ chance)
        return (
            weight @ down + still,
            rate_now,
            failed,
            weight @ lasted + spent,
        )
