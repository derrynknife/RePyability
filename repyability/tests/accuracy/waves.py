"""Right answers for a cold standby pair whose lives have a guaranteed time,
just after each multiple of it.

No unit fails before it has run for the guaranteed time ``g``, so what
happens by ``t`` is a sum: what follows the ``n``-th life to end past its
guarantee, for each ``n`` up to ``t / g``, which cannot start before ``n
g``. Each of these is a convolution of densities and chances, whose Laplace
transforms, with the factor ``exp(-n g s)`` taken out, are integrals over the
time past the guarantees; ``transform.Inversion`` turns each back into a
function of the time since ``n g``, and so keeps its digits as it starts.
"""

import numpy as np

from repyability.tests.accuracy.transform import Inversion, Shape, agreed

_POINTS, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def _steps(edges):
    """Gauss's points and weights on the steps between ``edges``."""
    half = 0.5 * np.diff(edges)[:, None]
    points = edges[:-1, None] + half + half * _POINTS
    return points.ravel(), (half * _WEIGHTS).ravel()


def _after(n: int, life: Shape, repair: Shape, switches: float, inversion):
    """What follows the ``n``-th life past its guarantee, by the time since
    ``n`` guarantees: the probability of being down after it, the downtime,
    and the expected failures of the pair and of its units.

    A unit is put to work with the other ready (``S``) or as the other's
    repair starts (``A``). At the end of its life it is down for a repair
    and works again (to ``S``) if the switch fails; the other takes over (to
    ``A``) if it is ready and the switch works; and if the other is still in
    repair the pair is down until that ends, and it works (to ``A``)."""
    s, back = inversion.s, inversion.transform
    g, dead = life.offset, life.at_once
    fails = 1 - switches

    def lasting(t):
        return repair.law.sf(t - repair.offset)

    def over(t):
        return repair.law.cdf(t - repair.offset)

    x, ends = Shape(life.law).points(0.0, inversion)
    r, chance = Shape(repair.law).points(0.0, inversion)
    r = r + repair.offset
    repaired, repairing = back(r, chance), inversion.rest(r, chance) / s
    alive = 1 - dead
    lived = alive * back(x, ends)
    ready = alive * back(x, ends * over(g + x))
    failing = alive * back(x, ends * lasting(g + x))
    # The repair outlasts the life, and ends past the guarantee.
    late = r > g
    taken = alive * back(r[late] - g, chance[late] * life.law.cdf(r[late] - g))
    # Down while it does.
    edges = np.exp(np.linspace(np.log(1e-9), np.log(inversion.until), 400))
    wide = np.diff(edges) > inversion.follows
    if wide.any():
        begin = edges[:-1][wide][0]
        even = np.arange(begin, inversion.until, inversion.follows)
        kink = [abs(repair.offset - g)]
        edges = np.unique(np.r_[edges[edges <= begin], even, kink])
    t, w = _steps(edges)
    waiting = alive * back(t, w * life.law.cdf(t) * lasting(g + t))

    none = np.zeros_like(s)
    in_s, in_a = none + 1, none
    past_s, past_a = none, none
    for k in range(n + 1):
        if k:
            past_s, past_a = in_s, in_a
            in_s = fails * repaired * (past_s * lived + past_a * ready)
            in_a = switches * (past_s * lived + past_a * ready)
            in_a = in_a + past_a * taken
        # Units dead on arrival, one after another.
        in_s = in_s / (1 - fails * dead * repaired)
        in_a = (in_a + switches * dead * in_s) / (1 - dead * repaired)
    failed = dead * in_s + past_s * lived + past_a * ready
    down = (fails * failed + dead * in_a) * repairing + past_a * waiting
    pair = fails * failed + dead * in_a + past_a * failing
    units = dead * (in_s + in_a) + (past_s + past_a) * lived
    return [
        inversion.back(each)[0]
        for each in (down, down / s, pair / s, units / s)
    ]


def values(life: Shape, repair: Shape, switches: float, t: float):
    """At ``t``, of a pair with one repair crew: the probability of being
    down, the downtime so far, and the expected failures of the pair and of
    its units (not a number where two settings of the inversion do not agree).
    """

    def summed(a: float, terms: int):
        out = np.zeros(4)
        for n in range(int(t // life.offset) + 1):
            since = t - n * life.offset
            if since > 0 and (n or life.at_once):
                inversion = Inversion([since], a, terms)
                out += _after(n, life, repair, switches, inversion)
        return out

    return agreed(summed(26.0, 60), summed(22.0, 80), 2e-4)


def both_down(life: Shape, repair: Shape, since: float) -> float:
    """The probability that a pair with a crew each and a sure switch is
    down ``since`` after twice its lives' guaranteed time, by both its
    units' first failures: both are still in repair."""

    # Closer near both ends of a piece, where a density may have no bound
    # and a repair may be far shorter than the time since.
    near = np.r_[np.geomspace(1e-60, 1e-12, 24), np.geomspace(1e-11, 0.5, 28)]
    x, w = _steps(np.r_[0.0, near])
    law, out = life.law, 0.0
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
            out += wide * weight * here * float((chance * still).sum())
    return out
