"""Parts that may be dead on arrival (a life with ``f0``), each replaced in
no time: one put in dead fails at that instant and the next is put in, until
one works. So where a part is put in, the dead ones come first, a geometric
number of them, ``k`` with chance ``f0 ** k (1 - f0)`` and ``f0 / (1 - f0)``
on average, whatever else happens; and the part that stays in has the life
given that it worked as it was put in, ``R(x) / R(0)``.

What follows a part from when it is put in is then worked out for those that
work (``survival_in``, ``hazard_in``), and the dead ones are added at each
instant a part is put in: at the start for a new part, and at each failure
and each planned replacement.
"""

from typing import Callable

import numpy as np

#: The chance of more dead ones than are counted.
_TAIL = 1e-13


def dead_share(model) -> float:
    """The chance a new part is dead on arrival (0 for a mixture's, whose
    ``sf`` at 0 is less than 1 by its weights' rounding alone)."""
    chance = float(np.ravel(model.ff(np.zeros(1)))[0])
    return chance if 1.0 - chance < 1.0 else 0.0


def dead_first(model) -> float:
    """How many new parts dead on arrival come, on average, before one that
    works."""
    dead = dead_share(model)
    return dead / (1.0 - dead)


def survival_in(model) -> Callable[..., np.ndarray]:
    """The survival function of a part that worked as it was put in."""
    works = 1.0 - dead_share(model)

    def survival(x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        lasts = np.asarray(model.sf(x), dtype=float).reshape(x.shape)
        return lasts if works == 1.0 else lasts / works

    return survival


def hazard_in(model) -> Callable[..., np.ndarray]:
    """The cumulative hazard of a part that worked as it was put in."""
    from repyability.rbd._point_availability import cumulative_hazard

    dead = dead_share(model)
    if not dead:
        return lambda x: cumulative_hazard(model, x)
    at_once = -np.log1p(-dead)
    return lambda x: np.maximum(cumulative_hazard(model, x) - at_once, 0.0)


def with_dead(
    P: np.ndarray, planned: np.ndarray, new: int, dead: float
) -> np.ndarray:
    """``P[i, k]``, the chance of ``i`` failures of parts that worked and of
    the outcome ``k``, with ``planned[k]`` planned replacements, as that of
    ``i`` failures in all: ``new`` parts are put in at the start, and one at
    each failure and planned replacement, each after its dead ones."""
    from scipy.stats import nbinom

    if not dead:
        return P
    i, k = np.nonzero(P)
    put_in = i + planned[k] + new
    most = int(put_in.max(initial=0))
    if not most:
        return P
    works = 1.0 - dead
    extra = np.arange(int(nbinom.isf(_TAIL, most, works)) + 2)
    out = np.zeros((P.shape[0] + extra.size - 1, P.shape[1]))
    for number in np.unique(put_in):
        these = put_in == number
        if not number:
            out[i[these], k[these]] += P[i[these], k[these]]
            continue
        chances = nbinom.pmf(extra, number, works)
        rows = i[these][:, None] + extra
        np.add.at(
            out,
            (rows, k[these][:, None]),
            P[i[these], k[these]][:, None] * chances,
        )
    kept = np.flatnonzero(out.any(axis=1))
    return out[: kept[-1] + 1]


def or_one_more(P: np.ndarray, chance: float) -> np.ndarray:
    """``P[i, k]`` with one failure more, with a ``chance`` of its own."""
    out = np.zeros((P.shape[0] + 1, P.shape[1]))
    out[:-1] = (1.0 - chance) * P
    out[1:] += chance * P
    return out
