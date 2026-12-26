"""The cheapest way to a target, each step towards a limit costing more
than the last (Mettas's cost of improvement): what
``RBD.cost_based_allocation`` and ``RepairableRBD.mttf_mttr_allocation``
work out, each with levers of its own."""

import math
import warnings
from typing import Callable, Iterator, NamedTuple, Tuple

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import OptimizeResult, brentq, minimize
from scipy.special import logsumexp, softmax

from repyability.utils.wrappers import outside_level

#: The levers are at the cheapest design where each is this near to it.
NEAR = 1e-9
#: The most steps that ``_at_one_price`` takes: from near it a few are enough.
STEPS = 50
#: Where the costs curve up less than this along the target, 1 being how they
#: do for levers that have nothing to do with each other, a design a long way
#: off may cost less.
FLAT = 0.5
#: A lever this far on is at its limit, to rounding.
LIMIT = 512.0


class Design(NamedTuple):
    """Levers ``v`` and the log of their cost; whether they are where no
    small change is cheaper to first order (``found``); how the costs curve
    along the target the way they rise least, and that way; and the solver's
    result they came from."""

    v: np.ndarray
    cost: float
    found: bool
    curved: float
    way: np.ndarray
    res: OptimizeResult


def least_cost(
    steepness: np.ndarray,
    shortfall: Callable[[np.ndarray], float],
    shortfall_gradient: Callable[[np.ndarray], np.ndarray],
    what: str,
) -> OptimizeResult:
    """The levers' ``v >= 0`` with the least total cost ``sum_i
    exp(steepness_i * expm1(v_i))`` that meet a target: ``shortfall(v)``,
    the system's log-odds less the target's, is at least 0. Lever ``i``
    has then closed all but ``exp(-v_i)`` of the gap to its limit.

    Searched for by SLSQP from the point where every lever costs the same.
    The log of the total cost grows as the gaps close (it is about 1e9 where
    one is left a billionth of what it was), so the solver minimises the
    log of that again, whose steps are of one size however close the
    target is to 1. It stops where that hardly falls, which may be some way
    short of the least cost, and ``_at_one_price`` goes the rest of it.

    Where parts side by side seldom work, more for fewer of them can cost
    less than some for each. The costs then curve little, or down, along the
    target from one to the other: from the first point, and from each design
    that is cheaper than those before it, the search goes on from as far as
    that way leads, and as far back.

    The result is the solver's, but for ``x``, which meets the target,
    ``fun``, the log of the total cost, and ``success``, whether the levers
    were found where no small change makes them cheaper; a warning says so
    where they were not. ``what`` names what is chosen in it."""

    def log_cost(v: np.ndarray) -> Tuple[float, np.ndarray]:
        costs = steepness * np.expm1(v)
        return float(logsumexp(costs)), softmax(costs) * steepness * np.exp(v)

    def scaled(v: np.ndarray) -> Tuple[float, np.ndarray]:
        value, slope = log_cost(v)
        return math.log1p(value), slope / (1.0 + value)

    def met(way: Callable[[float], np.ndarray]) -> np.ndarray:
        """The first point on the way from ``way(0)`` that meets the target
        (there is one, as the target is below what the limits allow)."""
        if shortfall(way(0.0)) >= 0.0:
            return way(0.0)
        far = 1.0
        while shortfall(way(far)) < 0.0 and far < LIMIT:
            far *= 2.0
        return way(brentq(lambda d: shortfall(way(d)), 0.0, far, xtol=1e-14))

    def settled(start: np.ndarray) -> Design:
        """Where the search from ``start`` settles."""
        res = minimize(
            scaled,
            start,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, None)] * len(steepness),
            constraints=[
                {"type": "ineq", "fun": shortfall, "jac": shortfall_gradient}
            ],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        v, found, curved, way = _at_one_price(
            np.where(res.x < 1e-9, 0.0, res.x),
            steepness,
            shortfall,
            shortfall_gradient,
        )
        # Close the last sliver of the target, with the levers in use.
        used = v > 0.0 if v.any() else np.ones(len(v))
        v = met(lambda d: v + d * used)
        return Design(v, log_cost(v)[0], found, curved, way, res)

    def far_off(v: np.ndarray, way: np.ndarray) -> Iterator[np.ndarray]:
        """The designs from ``v`` along ``way``, and back along it, to where
        the first of the levers that it lowers is at 0, those that it raises
        then taken on to the target."""
        way = np.where(np.abs(way) > 1e-3 * np.max(np.abs(way)), way, 0.0)
        for along in way, -way:
            lowered, raised = along < 0.0, along > 0.0
            if lowered.any() and raised.any():
                end = v + np.min(v[lowered] / -along[lowered]) * along
                if shortfall(end + LIMIT * raised) > 0.0:
                    yield met(lambda d: end + d * raised)

    start = met(lambda d: np.log1p(np.expm1(d) / steepness))
    matter = shortfall_gradient(start) > 0.0
    slope, _, rise = _prices(start, matter, steepness, shortfall_gradient)
    best = settled(start)
    look = [
        (best.v, best.curved, best.way),
        (start, *_flattest(matter, slope, rise)),
    ]
    while look:
        v, curved, way = look.pop()
        if curved < FLAT:
            for far in far_off(v, way):
                other = settled(far)
                if other.cost < best.cost - NEAR:
                    best = other
                    look.append((best.v, best.curved, best.way))
    res = best.res
    res.x, res.fun = best.v, best.cost
    res.success = best.found and best.curved > -NEAR
    res.message = "Every lever in use pays one price."
    if not res.success:
        res.message = "The levers in use do not all pay one price yet."
        warnings.warn(
            "the cost minimisation stopped before converging; the "
            f"{what} meets the target but may not be the cheapest.",
            stacklevel=outside_level(),
        )
    return res


def _prices(
    v: np.ndarray,
    used: np.ndarray,
    steepness: np.ndarray,
    slopes: Callable[[np.ndarray], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How fast the system's log-odds rise with each of the levers ``v``, the
    log of the price each pays for them, how fast its cost rises over how
    fast they do, and how fast the log of the price of each one ``used``
    rises with each of those: the cost's part, less the slopes', from a small
    difference."""
    slope = slopes(v)
    with np.errstate(divide="ignore", invalid="ignore"):
        price = steepness * np.expm1(v) + np.log(steepness / slope) + v
    rise = np.diag((1.0 + steepness * np.exp(v))[used])
    for column, lever in enumerate(np.flatnonzero(used)):
        near = v.copy()
        near[lever] += 1e-7
        change = np.log(slopes(near)[used] / slope[used])
        rise[:, column] -= change / (near[lever] - v[lever])
    return slope, price, rise


def _at_one_price(
    v: np.ndarray,
    steepness: np.ndarray,
    shortfall: Callable[[np.ndarray], float],
    slopes: Callable[[np.ndarray], np.ndarray],
) -> Tuple[np.ndarray, bool, float, np.ndarray]:
    """The levers from ``v``, near the cheapest ones, on to where each one
    in use pays the same price for the system's log-odds (``_prices``) and
    one at 0 would pay no less: no small change is then cheaper to first
    order. By Newton's method on the logs of the prices, and the target met.
    With them, whether they were reached, and how the costs curve there (see
    ``_flattest``)."""
    matters = slopes(v) > 0.0
    v = np.where(matters, v, 0.0)
    used = v > 0.0
    for _ in range(STEPS):
        used = used if used.any() else matters
        slope, price, rise = _prices(v, used, steepness, slopes)
        by_one, by_own = np.linalg.solve(
            rise, np.c_[np.ones(len(rise)), price[used]]
        ).T
        one = (slope[used] @ by_own - shortfall(v)) / (slope[used] @ by_one)
        step = one * by_one - by_own
        size = np.max(np.abs(step))
        v[used] = np.maximum(v[used] + step * 0.5 / max(size, 0.5), 0.0)
        if not v[used].all():
            used = v > 0.0  # (a lever that is worth nothing at that price)
        elif size < NEAR:
            worth = ~used & (price < one - NEAR)
            if not worth.any():
                return v, True, *_flattest(used, slope, rise)
            used = used | worth
    return v, False, 1.0, np.zeros(len(v))


def _flattest(used, slope, rise) -> Tuple[float, np.ndarray]:
    """How the costs of the levers ``used`` curve along the target, the way
    they curve up least, and that way: ``slope`` times ``rise`` (see
    ``_prices``), each lever's own curve taken as 1. Where they pay one price
    and it is below 0, it is no least cost but a saddle, and that way leads
    down."""
    way = np.zeros(len(used))
    curve = slope[used][:, None] * rise
    scale = 1.0 / np.sqrt(np.abs(np.diag(curve)))
    along = null_space((scale * slope[used])[None])
    if not along.size:
        return 1.0, way
    curve = along.T @ (scale[:, None] * curve * scale) @ along
    values, ways = np.linalg.eigh((curve + curve.T) / 2.0)
    way[used] = scale * (along @ ways[:, 0])
    return float(values[0]), way
