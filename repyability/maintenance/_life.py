"""A part's life, as the calendar's solvers ask for it: its survival over
arrays of ages, its mean, and the age by which all but few of the units
that fail have failed.

Some new parts may be dead on arrival (``_dead_on_arrival``). The life here
is that of a part that worked as it was put in, and what the dead ones before
it cost (``dead_cost``) is charged wherever a part is put in."""

import math
from typing import Callable

import numpy as np

from repyability.maintenance._dead_on_arrival import dead_first, dead_share

#: The share of the units that fail left at the oldest age on a grid.
FAR = 1e-9
#: The share of them left at the age taken as a life's span, for the windows
#: the policy at a time is worked out over.
SPAN = 1e-3


def _survival(part) -> Callable[[np.ndarray], np.ndarray]:
    """The survival function of the part, working as it was put in, over an
    array of ages."""
    sf = part.reliability_function
    alive = 1.0 - dead_share(part.reliability)

    def survival(ages):
        ages = np.asarray(ages, float)
        with np.errstate(all="ignore"):
            try:
                out = np.asarray(sf(ages), float)
                if out.shape != ages.shape:
                    raise ValueError
            except (TypeError, ValueError):
                out = np.array([float(np.ravel(sf(a))[0]) for a in ages])
        return np.clip(np.nan_to_num(out, nan=0.0) / alive, 0.0, 1.0)

    return survival


def dead_cost(part, failure: float) -> float:
    """What the parts dead on arrival cost, on average, each time one that
    works is put in: each fails at once."""
    return failure * dead_first(part.reliability)


def _mean(part, sf) -> float:
    """The mean life of a part working as it was put in."""
    from repyability.rbd._model_utils import MODEL_ERRORS, model_mean

    try:
        alive = 1.0 - dead_share(part.reliability)
        mean = float(model_mean(part.reliability)) / alive
    except MODEL_ERRORS:
        mean = math.nan
    if not 0.0 < mean < math.inf:
        mean = _age_where(sf, 0.5, 1.0)
    return mean


#: How far a life is looked at, in its own scale, for units that never
#: fail.
NEVER = 2.0**200


def never_failing(sf, scale: float = 1.0) -> float:
    """The share of units that never fail (0 where it is less than ``FAR``:
    what is left so late of a life with a long tail)."""
    share = float(sf(np.array([NEVER * scale]))[0])
    return share if share > FAR else 0.0


def _age_where(sf, chance: float, scale: float) -> float:
    """The age by which all but the share ``chance`` of the units that do
    fail have failed: doubled from ``scale`` past it, then halved down to
    it."""
    never = never_failing(sf, scale)
    chance = never + chance * (1.0 - never)
    low, high = 0.0, scale
    while float(sf(np.array([high]))[0]) > chance:
        low, high = high, 2.0 * high
    for _ in range(60):
        middle = 0.5 * (low + high)
        if float(sf(np.array([middle]))[0]) > chance:
            low = middle
        else:
            high = middle
    return high


def _span(part) -> float:
    """The age by which all but ``SPAN`` of the units that fail have
    failed."""
    sf = _survival(part)
    return _age_where(sf, SPAN, _mean(part, sf))
