"""The cheapest way to a target, each step towards a limit costing more
than the last (Mettas's cost of improvement): what
``RBD.cost_based_allocation`` and ``RepairableRBD.mttf_mttr_allocation``
work out, each with levers of its own."""

import math
import warnings
from typing import Callable, Tuple

import numpy as np
from scipy.optimize import OptimizeResult, brentq, minimize
from scipy.special import logsumexp, softmax

from repyability.utils.wrappers import outside_level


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

    Solved by SLSQP from the point where every lever costs the same. The
    log of the total cost grows as the gaps close (it is about 1e9 where
    one is left a billionth of what it was), so the solver minimises the
    log of that again, whose steps are of one size however close the
    target is to 1.

    The result is the solver's, but for ``x``, which meets the target and
    leaves a lever within a hair of 0 at 0, and ``fun``, the log of the
    total cost. A warning says so where the solver stopped before it
    converged; ``what`` names what is chosen in it."""

    def log_cost(v: np.ndarray) -> Tuple[float, np.ndarray]:
        costs = steepness * np.expm1(v)
        return float(logsumexp(costs)), softmax(costs) * steepness * np.exp(v)

    def scaled(v: np.ndarray) -> Tuple[float, np.ndarray]:
        value, slope = log_cost(v)
        return math.log1p(value), slope / (1.0 + value)

    def met(way: Callable[[float], np.ndarray]) -> np.ndarray:
        """The first point on the way from ``way(0)`` that meets the target
        (there is one, as the target is below what the limits allow)."""
        far = 1.0
        while shortfall(way(far)) < 0.0 and far < 512.0:
            far *= 2.0
        return way(brentq(lambda d: shortfall(way(d)), 0.0, far, xtol=1e-14))

    res = minimize(
        scaled,
        met(lambda d: np.log1p(np.expm1(d) / steepness)),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, None)] * len(steepness),
        constraints=[
            {"type": "ineq", "fun": shortfall, "jac": shortfall_gradient}
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    v = np.where(res.x < 1e-9, 0.0, res.x)
    if shortfall(v) < 0.0:
        # Close the solver's last sliver of constraint tolerance, with the
        # levers in use.
        used = v > 0.0 if v.any() else np.ones(len(v))
        v = met(lambda d: v + d * used)
    res.x = v
    res.fun = log_cost(v)[0]
    if not res.success:
        warnings.warn(
            "the cost minimisation stopped before converging "
            f"({res.message}); the {what} meets the target but may not be "
            "the cheapest.",
            stacklevel=outside_level(),
        )
    return res
