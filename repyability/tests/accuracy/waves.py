"""Right answers for a cold standby pair with one repair crew whose lives or
repairs cannot end before some time, just after each multiple of it.

No unit fails before it has run for its guaranteed time ``g``, and no repair
is over before its own, ``r`` (all of it, for a repair of a fixed length). So
what happens by ``t`` is a sum: what follows after so many of the one wait and
so many of the other, which starts no sooner than they are over, and is smooth
from then on. Each part is a sum of products of densities and chances, whose
Laplace transforms, with the factor ``exp(-w s)`` of its waits ``w`` taken
out, are integrals over the time past them; ``transform.Inversion`` turns each
back into a function of the time since, and so keeps its digits as it starts.
"""

from typing import Dict, Tuple

import numpy as np

from repyability.tests.accuracy.transform import Inversion, Shape, agreed

_POINTS, _WEIGHTS = np.polynomial.legendre.leggauss(12)

#: Transforms by the waits they come after: so many lives' and repairs'.
Parts = Dict[Tuple[int, int], np.ndarray]
#: The most waits of a repair that are told apart. Where more are over, the
#: bends that they make are slight.
MOST = 12


class Fixed:
    """The law of a time past a guarantee that is all of it."""

    @staticmethod
    def cdf(t):
        return np.where(np.asarray(t) >= 0, 1.0, 0.0)

    @staticmethod
    def sf(t):
        return np.where(np.asarray(t) >= 0, 0.0, 1.0)


def _steps(edges):
    """Gauss's points and weights on the steps between ``edges``."""
    half = 0.5 * np.diff(edges)[:, None]
    points = edges[:-1, None] + half + half * _POINTS
    return points.ravel(), (half * _WEIGHTS).ravel()


def _sum(*terms: Parts) -> Parts:
    out: Parts = {}
    for each in terms:
        for key, x in each.items():
            out[key] = out[key] + x if key in out else x
    return out


def _share(share: float, terms: Parts) -> Parts:
    return {key: share * x for key, x in terms.items()}


def _product(one: Parts, other: Parts, last=None) -> Parts:
    """``one`` and then ``other``: after all waits, or those of ``last``
    alone."""
    out: Parts = {}
    for (i, j), x in one.items():
        for (k, m), y in other.items():
            key = i + k, j + m
            if last is None or key == last:
                out[key] = out[key] + x * y if key in out else x * y
    return out


class _Pair:
    """The pair as its transforms at an ``inversion``'s ``s``. A unit is put to
    work with the other ready (``S``) or as the other's repair starts (``A``).
    At the end of its life it is down for a repair and works again (to ``S``)
    if the switch fails; the other takes over (to ``A``) if it is ready and
    the switch works; and if the other is still in repair the pair is down
    until that ends, and it works (to ``A``). A repair of no time is over once
    what fails at the same instant has failed: before any life that begins
    with it, but one dead on arrival."""

    def __init__(self, life: Shape, repair: Shape, wait: float, inversion):
        g, r = life.offset, repair.offset
        s = inversion.s
        fixed = isinstance(repair.law, Fixed)
        self.one = one = np.ones_like(s)
        self.waits = g, wait
        self.live = (int(g > 0), 0)
        self.back = (0, int(wait > 0))
        alive, dead = 1 - life.at_once - life.never, life.at_once

        # The time past a wait, close to 0 and to where a time starts.
        edges = np.r_[
            0.0, np.geomspace(1e-60, 1e-9, 170), np.geomspace(2e-9, 1, 160)
        ]
        edges = edges * inversion.until
        wide = np.diff(edges) > inversion.follows
        if wide.any():
            begin = edges[:-1][wide][0]
            even = np.arange(begin, inversion.until, inversion.follows)
            edges = np.r_[edges[edges <= begin], even]
        apart = abs(r - g)
        near = apart * (1 + np.r_[0, np.geomspace(1e-9, 1, 40)])
        edges = np.unique(np.r_[edges, near[near < inversion.until]])
        x, w = _steps(edges)

        def over(values):
            return inversion.transform(x, w * values)

        none, some = repair.at_once, 1 - repair.at_once  # take (no) time

        def ended(t):
            return some * repair.law.cdf(t - r)  # but those of no time

        def lasting(t):
            return some * repair.law.sf(t - r)

        lived, density = life.law.cdf, life.law.pdf(x)
        if fixed:
            y, chance = np.zeros(1), np.ones(1)
        else:
            y, chance = Shape(repair.law).points(0.0, inversion)
        y, chance = y + r - wait, some * chance
        mended = inversion.transform(y, chance)
        if wait:
            repairing = {(0, 0): some * one / s, self.back: -mended / s}
        else:
            repairing = {(0, 0): inversion.rest(y, chance) / s}
        ends = {self.live: alive * over(density)}
        if wait > g:
            late = life.law.pdf(wait - g + x)
            slow = {self.back: alive * over(late * ended(wait + x))}
            failing = _sum(_share(some, ends), _share(-1, slow))
            taken = chance * lived(wait - g + y)
            down = {
                self.live: alive * some * over(lived(x)),
                self.back: -alive
                * over(lived(wait - g + x) * ended(wait + x)),
            }
            back = {self.back: alive * inversion.transform(y, taken)}
        else:
            slow = {self.live: alive * over(density * ended(g + x))}
            failing = {self.live: alive * over(density * lasting(g + x))}
            down = {self.live: alive * over(lived(x) * lasting(g + x))}
            z = y + wait - g
            taken = np.where(z > 0, chance * lived(z), 0.0)
            back = {
                self.live: alive * inversion.transform(np.maximum(z, 0), taken)
            }
        ready = _sum(_share(none, ends), slow)
        self.repair = _sum({(0, 0): none * one}, {self.back: mended})
        self.repairing = repairing
        # Units dead on arrival fail at once, as the other's repair starts.
        begun = {(0, 0): dead * one}
        self.ends, self.ready = _sum(begun, ends), ready
        self.failing = _sum(begun, failing)
        self.taken = _sum(_share(dead, self.repair), back)
        self.down = _sum(_share(dead, repairing), down)

    def after(self, key) -> float:
        return key[0] * self.waits[0] + key[1] * self.waits[1]

    def values(self, switches: float, last):
        """What the pair has done, after the waits of ``last``: the transforms
        of the probability of being down, and of the failures of the pair and
        of its units."""
        fails, none = 1 - switches, 0 * self.one
        s_to_s = _share(fails, _product(self.ends, self.repair))
        s_to_a = _share(switches, self.ends)
        a_to_s = _share(fails, _product(self.ready, self.repair))
        a_to_a = _sum(_share(switches, self.ready), self.taken)
        moves = s_to_s, s_to_a, a_to_s, a_to_a
        ss, sa, as_, aa = (each.get((0, 0), none) for each in moves)
        rest = [
            {key: x for key, x in each.items() if key != (0, 0)}
            for each in moves
        ]
        inverse = 1 / ((1 - ss) * (1 - aa) - sa * as_)
        in_s: Parts = {}
        in_a: Parts = {}
        for key in _keys(self.waits, self.after(last)):
            to_s, to_a = (
                _sum(
                    _product(in_s, rest[k], key),
                    _product(in_a, rest[k + 2], key),
                ).get(key, none)
                for k in (0, 1)
            )
            if key == (0, 0):
                to_s = to_s + 1
            in_s[key] = (to_s * (1 - aa) + to_a * as_) * inverse
            in_a[key] = (to_a * (1 - ss) + to_s * sa) * inverse
        unswitched = _share(
            fails, _sum(_product(in_s, self.ends), _product(in_a, self.ready))
        )
        down = _sum(
            _product(unswitched, self.repairing), _product(in_a, self.down)
        )
        pair = _sum(unswitched, _product(in_a, self.failing))
        units = _product(_sum(in_s, in_a), self.ends)
        return [each.get(last, none) for each in (down, pair, units)]


def _keys(waits, until: float):
    """The numbers of waits that are over ``until`` then, in order."""
    ranges = [range(int(until / w) + 2) if w > 0 else (0,) for w in waits]
    keys = [(i, j) for i in ranges[0] for j in ranges[1]]

    def after(key):
        return key[0] * waits[0] + key[1] * waits[1]

    return sorted(
        (key for key in keys if after(key) <= until * (1 + 1e-14)),
        key=lambda key: (after(key), key),
    )


def values(life: Shape, repair: Shape, switches: float, t: float):
    """At ``t``, of a pair with one repair crew: the probability of being
    down, the downtime so far, and the expected failures of the pair and of
    its units (not a number where two settings of the inversion do not
    agree)."""
    wait = repair.offset if t < MOST * repair.offset else 0.0
    waits = life.offset, wait

    def summed(a: float, terms: int):
        out = np.zeros(4)
        for key in _keys(waits, t):
            since = t - key[0] * waits[0] - key[1] * waits[1]
            if since <= 0:
                continue
            inversion = Inversion([since], a, terms)
            pair = _Pair(life, repair, wait, inversion)
            down, fails, units = pair.values(switches, key)
            s = inversion.s
            out += [
                inversion.back(each)[0]
                for each in (down, down / s, fails / s, units / s)
            ]
        return out

    return agreed(summed(26.0, 60), summed(22.0, 80), 2e-4)


def both_down(life: Shape, repair: Shape, since: float) -> float:
    """The probability that a pair with a crew each and a sure switch is
    down ``since`` after twice its lives' guaranteed time, by both its
    units' first failures: both are still in repair."""

    # Closer near both ends of a piece, where a density may have no bound
    # and a repair may be far shorter than the time since.
    near = np.r_[np.geomspace(1e-60, 1e-12, 48), np.geomspace(1e-11, 0.5, 28)]
    x, w = _steps(np.r_[0.0, near])
    law, out = life.law, 0.0
    some = 1 - repair.at_once  # of either's repairs take time
    kink = min(repair.offset, since)
    for start, end in ((0.0, kink), (kink, since)):
        wide = end - start
        # So long in the second repair (and the rest of the time, each with
        # its digits), which the lives past their guarantees share.
        spent = np.r_[start + wide * x, end - wide * x]
        rest = np.r_[since - start - wide * x, since - end + wide * x]
        for repairing, lived, weight in zip(spent, rest, np.r_[w, w]):
            if not wide * lived > 0:
                continue
            one, other = lived * x, lived * (1 - x)
            chance = lived * w * law.pdf(one) * law.pdf(other)
            last = life.offset + since - repair.offset
            still = repair.law.sf(last - one) + repair.law.sf(last - other)
            here = repair.law.sf(repairing - repair.offset)
            each = weight * here * float((chance * still).sum())
            out += wide * some**2 * each
    return out
