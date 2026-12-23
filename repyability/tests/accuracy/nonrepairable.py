"""Systems that are not repaired: every state of the components counted."""

import itertools

import mpmath
import numpy as np
import surpyval as surv

from repyability import NonRepairableRBD
from repyability.tests.accuracy.standard import Answer, drawn, problem


@problem("closed form: 1/(3a) + 1/(2b) worked by hand")
def two_out_of_three():
    """Three alike parts of failure rate 1/1,000 an hour, two needed: the
    mean life is 5/6 of one part's, and R(t) = 3R^2 - 2R^3."""
    rate = 1e-3
    rbd = NonRepairableRBD(
        [("s", i) for i in "abc"] + [(i, "v") for i in "abc"] + [("v", "t")],
        {i: surv.Exponential.from_params([rate]) for i in "abc"}
        | {"v": surv.FixedEventProbability.from_params(0.0)},
        k={"v": 2},
    )
    t = np.array([1e-3, 1.0, 100.0, 1000.0, 5000.0])
    r = np.exp(-rate * t)
    q = -np.expm1(-rate * t)
    yield Answer("NonRepairableRBD.sf", rbd.sf(t), 3 * r**2 - 2 * r**3)
    yield Answer("NonRepairableRBD.ff", rbd.ff(t), q * q * (3 - 2 * q))
    yield Answer("NonRepairableRBD.mean", rbd.mean(), 5 / 6 / rate)


@drawn("every state of the parts counted, in 40-digit arithmetic")
def bridge(rng):
    """A bridge of five parts of Weibull lives drawn from the range."""
    scale = 1000 * np.exp(rng.uniform(-1, 1, 5))
    shape = rng.uniform(0.5, 5, 5)
    parts = "abcde"
    rbd = NonRepairableRBD(
        [
            ("s", "a"),
            ("s", "b"),
            ("a", "c"),
            ("b", "c"),
            ("a", "d"),
            ("c", "d"),
            ("c", "e"),
            ("b", "e"),
            ("d", "t"),
            ("e", "t"),
        ],
        {
            p: surv.Weibull.from_params([scale[i], shape[i]])
            for i, p in enumerate(parts)
        },
    )
    t = np.sort(1000 * np.exp(rng.uniform(-7, 1, 6)))
    with mpmath.workdps(40):
        right = []
        for x in t:
            down = [
                -mpmath.expm1(
                    -((mpmath.mpf(x) / mpmath.mpf(a)) ** mpmath.mpf(b))
                )
                for a, b in zip(scale, shape)
            ]
            fails = mpmath.mpf(0)
            for up in itertools.product((0, 1), repeat=5):
                a, b, c, d, e = up
                works = d and (a or (c and b)) or e and (b or (c and a))
                works = (a and d) or (b and e) or (c and (a or b) and (d or e))
                if not works:
                    fails += mpmath.fprod(
                        1 - q if u else q for u, q in zip(up, down)
                    )
            right.append(float(fails))
    yield Answer("NonRepairableRBD.ff", rbd.ff(t), right)
