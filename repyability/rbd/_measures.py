"""The measures and lives that are functions of a system's values (#315).

Each importance measure is a function of the system's probabilities of
working and of failing, with an element held working or failed, and the
elements' own. A diagram's (``rbd.py``), a fault tree's
(``fault_tree.py``) and a network's (``network.py``) differ in how those
values are worked out (a decomposition, the top event conditioned, a
decision diagram replayed with an element held), not in the measures. The
ratios are here, as a network takes them; a diagram's are worked out on its
decomposition's arrays in ``rbd.py``. With them, what a measure over time
or a life needs of the system's values, which the three share: what each
gives of itself (``SystemValues``, which the Barlow-Proschan importance is
worked out from in ``_barlow_proschan.py``), an element's failure density,
each element's part of the system's, and the inversion of the reliability
for a B-life.
"""

import math
from inspect import signature
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
from scipy.optimize import brentq

from repyability.rbd._degradation import density_by_differences
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    always_works,
    distribution_name,
    failure_time_scale,
    is_fixed_probability,
    nonparametric,
)
from repyability.rbd.helper_classes import (
    PerfectReliability,
    PerfectUnreliability,
    perfect_class,
)
from repyability.rbd.routes import REFUSED
from repyability.utils.checks import is_number

#: A time past every finite life: what a system's reliability is there, it
#: never loses.
LATE = 1e300


class SystemValues(NamedTuple):
    """What a measure over time needs of a system, a diagram, a fault tree,
    a network or a phase of a mission, whose elements' names are its own.

    ``elements(t)`` gives every element's probability of working and its
    probability of having failed by each of the times ``t``, and
    ``system(p, q)`` the system's two at the elements' ``p`` and ``q``, each
    worked out in its own right, so that a small one keeps its digits.
    ``importances(p, q)`` gives how fast the system's probability of failing
    rises with each element's, its Birnbaum importance, and those two. The
    members of a common-cause group are alike and fail together, so theirs
    rise together: ``groups`` are the names of each one's members, under
    which it gives how fast the system's rises with theirs."""

    elements: Callable[[np.ndarray], Tuple[dict, dict]]
    system: Callable[[dict, dict], Tuple[np.ndarray, np.ndarray]]
    importances: Callable[[dict, dict], Tuple[dict, np.ndarray, np.ndarray]]
    groups: Tuple[Tuple[Hashable, ...], ...] = ()

    def element(self, name: Hashable) -> Hashable:
        """The element that ``name``, one of the ``importances``, is of: a
        group's first member, which the others are like."""
        return name[0] if name in self.groups else name  # type: ignore


class Stretch(NamedTuple):
    """The ``values`` of a system from the time ``start`` to ``end``: a
    phase of a mission, which works by a diagram of its own."""

    start: float
    end: float
    values: SystemValues


def gained(before: Tuple, after: Tuple) -> np.ndarray:
    """What a probability of having failed gains from one state to a later
    one, each given as the probabilities of working and of having failed:
    the change of whichever is the smaller, which keeps its precision."""
    (works, fails), (works_after, fails_after) = before, after
    return np.where(
        np.asarray(fails_after) <= 0.5,
        fails_after - fails,
        works - works_after,
    )


def held_difference(
    base: Tuple[float, float],
    works: Tuple[float, float],
    failed: Tuple[float, float],
) -> Tuple[float, float, float]:
    """A component's Birnbaum importance, ``R(works) - R(failed)``, its
    improvement potential, ``R(works) - R``, and the fall with it failed,
    ``R - R(failed)``, from the mission's reliability and unreliability
    ``base`` and with it held working and failed, each taken from the
    probabilities of succeeding or of failing, whichever are the smaller
    (a difference of values near 1 would cancel)."""
    (success, failure), (r_works, f_works), (r_failed, f_failed) = (
        base,
        works,
        failed,
    )
    if success <= failure:
        return r_works - r_failed, r_works - success, success - r_failed
    return f_failed - f_works, failure - f_works, f_failed - failure


def improvement_potential(
    birnbaum: Mapping, q: Mapping
) -> Dict[Hashable, Any]:
    """Each element's improvement potential, ``R(i working) - R``: its
    Birnbaum importance times its probability of failing ``q``, so that a
    small one keeps its precision."""
    return {name: value * q[name] for name, value in birnbaum.items()}


def risk_achievement_worth(
    fails_held: Mapping, fails: Any
) -> Dict[Hashable, Any]:
    """Each element's risk achievement worth: the system's probability of
    failing with the element held failed, over its probability of failing
    as it is (inf, or nan at 0/0, where that is 0: a system that cannot
    fail, no cause for a warning)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {name: value / fails for name, value in fails_held.items()}


def risk_reduction_worth(
    fails: Any, fails_held: Mapping
) -> Dict[Hashable, Any]:
    """Each element's risk reduction worth: the system's probability of
    failing as it is over that with the element held working. An element
    whose working ends the risk is worth infinitely much, which is no
    cause for a warning."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {name: fails / value for name, value in fails_held.items()}


def criticality_importance(
    birnbaum: Mapping, member: Mapping, system: Any
) -> Dict[Hashable, Any]:
    """Each element's criticality importance: its Birnbaum importance times
    its own probability (``member``: of failing, for the failure-oriented
    form, or of working, for the success-oriented one) over the system's
    (of failing, or of working); nan where the system's is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            name: np.where(system > 0, value * member[name] / system, np.nan)
            for name, value in birnbaum.items()
        }


def fussell_vesely(numerators: Mapping, fails: Any) -> Dict[Hashable, Any]:
    """Each element's Fussell-Vesely importance: the probability that a
    minimal cut set containing it has failed (or the sum of the sets'
    probabilities, the rare-event approximation), over the system's
    probability of failing; nan where that is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {name: value / fails for name, value in numerators.items()}


def model_scale(model) -> float:
    """A typical failure time of an element's model (see
    ``failure_time_scale``), or NaN where it has none: a fixed probability,
    or a model whose mean cannot be worked out."""
    if is_fixed_probability(model):
        return float("nan")
    try:
        return float(failure_time_scale(model))
    except MODEL_ERRORS:
        return float("nan")


def difference_steps(x: np.ndarray, dx: float, scale) -> np.ndarray:
    """The steps of a finite difference at the times ``x``: ``dx`` of each
    time, and at 0, where there is none to be relative to, ``dx`` of
    ``scale()``, a typical failure time (1 if there is none), so that the
    step does not depend on the unit of time."""
    step = dx * np.abs(x)
    if np.any(step == 0.0):
        typical = scale()
        typical = typical if np.isfinite(typical) and typical > 0 else 1.0
        step = np.where(step == 0.0, dx * typical, step)
    return step


def life_edges(model) -> Optional[np.ndarray]:
    """The times at which a parametric life (or one of a diagram's) may
    start to fail, its offset or its distribution's start, and by which it
    has if it ends at one (a uniform life's), where its density may jump or
    have no bound; None for a model that says nothing of them."""
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD
    from repyability.rbd.repeated_node import RepeatedNode

    if isinstance(model, float) or always_works(model):
        return np.empty(0)
    if isinstance(model, RepeatedNode):
        return life_edges(model.model)
    if isinstance(model, NonRepairableRBD):
        each = [life_edges(own) for own in model.reliabilities.values()]
        given = [own for own in each if own is not None]
        if len(given) < len(each):
            return None
        return np.concatenate([np.empty(0), *given])
    if is_fixed_probability(model):
        return np.empty(0)
    offset: Any = getattr(model, "gamma", None)
    if not is_number(offset):
        return None
    try:
        with np.errstate(all="ignore"):
            ends = np.asarray(model.qf(np.array([0.0, 1.0])), dtype=float)
    except MODEL_ERRORS:
        ends = np.empty(0)
    edges = np.append(ends.ravel(), float(offset))
    return np.unique(edges[np.isfinite(edges) & (edges > 0.0)])


def _never_dense(model) -> bool:
    """Whether a model fails with a probability at one time alone, if at
    all, so that its failures have no density: a probability of failing, or
    a life that is always the same."""
    return (
        is_fixed_probability(model)
        or distribution_name(model) == "ExactEventTime"
        or perfect_class(model) in (PerfectReliability, PerfectUnreliability)
    )


def _own_density(model, x: np.ndarray) -> Optional[np.ndarray]:
    """A model's own failure density (its ``df``) at the times ``x``, or None
    where it has none to take: a fit that goes in steps, one of surpyval's
    that loses its digits (see ``density_by_differences``), a model with no
    ``df``, and a group of units that may fail at one given instant, whose
    refuses."""
    if nonparametric(model) or density_by_differences(model):
        return None
    try:
        # (Most give the share dead on arrival at 0, unless asked not to.)
        apart = "continuous" in signature(model.df).parameters
        with np.errstate(all="ignore"):
            found = model.df(x, continuous=True) if apart else model.df(x)
    except MODEL_ERRORS:
        return None
    # (surpyval's Bayesian fits give an infinite one as the largest number.)
    out = np.asarray(found, dtype=float).reshape(x.shape)
    return np.where(out == np.finfo(float).max, np.inf, out)


def differenced(models: Mapping[Hashable, Any]) -> List[str]:
    """The names of the elements, of those with the ``models``, whose failure
    density is worked out by differences (see ``density``)."""
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    def gives_its_own(model) -> bool:
        if _never_dense(model):
            return True
        if isinstance(model, NonRepairableRBD):  # as its own nodes' are
            return not differenced(model.reliabilities)
        routes = getattr(model, "analysis_routes", None)
        if routes is None:
            return _own_density(model, np.ones(1)) is not None
        # (A life that RePyability works out may have to be worked out first:
        # it is not asked.)
        route = routes().get("df")
        return route is not None and not (
            route.route == REFUSED or route.may_refuse
        )

    return sorted(
        str(name) for name in models if not gives_its_own(models[name])
    )


def density(model, x: np.ndarray, dx: float = 1e-6) -> np.ndarray:
    """An element's failure density at the times ``x``: its model's own
    (``df``) where it has one, else by differences of its probability of
    failing, of a relative step ``dx`` (see ``_slope``). A share dead on
    arrival is a probability at 0, not a density, and is left out."""
    if _never_dense(model):
        return np.zeros(x.shape)
    found = _own_density(model, x)
    return _slope(model, x, dx) if found is None else found


def _slope(model, x: np.ndarray, dx: float) -> np.ndarray:
    """An element's failure density at the times ``x`` by differences of its
    probability of failing, of a relative step ``dx``: from ``x`` on, so that
    at the instant its life starts, or changes, it is the density just after;
    or for a fit that goes in steps, over the width that is asked for about
    ``x``."""
    step = difference_steps(x, dx, lambda: model_scale(model))

    def chances(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        works = np.asarray(model.sf(t), dtype=float).reshape(x.shape)
        if not hasattr(model, "ff"):
            return works, 1.0 - works
        return works, np.asarray(model.ff(t), dtype=float).reshape(x.shape)

    if nonparametric(model):
        before = np.maximum(x - step, 0.0)
        change = gained(chances(before), chances(x + step))
        return change / (x + step - before)
    # (Of the second order: twice the slope over one step less that over two.)
    now = chances(x)
    once, twice = (gained(now, chances(x + k * step)) for k in (1.0, 2.0))
    out = np.clip((2.0 * once - 0.5 * twice) / step, 0.0, None)
    # From 0 on the failures go as a power of the time, which the two tell:
    # as the time itself, or the density starts at 0 or is infinite there.
    with np.errstate(divide="ignore", invalid="ignore"):
        power = np.where(x == 0.0, np.log2(twice / once), 1.0)
    out = np.where(power > 1.0 + 1e-4, 0.0, out)
    return np.where(power < 1.0 - 1e-4, np.inf, out)


def vesely_rate(frequency, availability) -> np.ndarray:
    """The Vesely rate, or conditional failure intensity: how often a system
    fails per unit of the time it is up, its failure frequency over its
    availability (``nan`` where it is never up)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(frequency, dtype=float) / np.asarray(
            availability, dtype=float
        )


def invert_reliability(
    sf: Callable[[float], float], target, upper_bound: Optional[float] = None
):
    """Solve ``sf(t) == target`` for ``t >= 0``: the time a system's
    reliability falls to ``target``; for each target, as an array, if
    ``target`` is one.

    ``sf`` maps a time to the system's reliability, non-increasing, so the
    solution is unique: the crossing is bracketed between 0 and
    ``upper_bound``, found by doubling from 1 unless given, and found with
    Brent's method. Raises ``ValueError`` if ``target`` is not in (0, 1),
    exceeds the reliability at 0 or what the reliability never falls below
    (a part of the system that never fails: it is then never reached), or
    cannot be bracketed below ``upper_bound``.
    """
    if np.ndim(target) > 0:
        targets = np.asarray(target, dtype=float)
        return np.array(
            [
                invert_reliability(sf, float(t), upper_bound)
                for t in targets.ravel()
            ]
        ).reshape(targets.shape)
    if not 0.0 < target < 1.0:
        raise ValueError("target reliability must be in (0, 1).")
    r0 = float(sf(0.0))
    if target > r0:
        raise ValueError(
            f"target reliability {target} exceeds the system reliability "
            f"at t=0 ({r0:.6g}); it is never reached."
        )

    def f(t):
        return float(sf(t)) - target

    hi = upper_bound
    if hi is None:
        hi = 1.0
        for _ in range(1000):
            if f(hi) < 0.0:
                break
            hi *= 2.0
        else:
            # Doubled past every finite time: the reliability never falls
            # that far (a part of the system never fails).
            floor = float(sf(LATE))
            raise ValueError(
                f"target reliability {target} is never reached: the system "
                f"reliability never falls below {floor:.6g} (a part of the "
                "system never fails)."
            )
    # brentq's tolerance is absolute (2e-12): the bracket is halved down to
    # the time, and the tolerance of one below 1 taken of its size.
    while hi > 0.0 and f(hi / 2.0) < 0.0:
        hi /= 2.0
    return float(brentq(f, 0.0, hi, xtol=2e-12 * min(hi, 1.0)))


def invert_life(sf: Callable, ff: Callable, shares: np.ndarray) -> np.ndarray:
    """The times by which a life, whose survival function is ``sf`` and
    CDF ``ff``, has ended with probability ``shares`` (each strictly
    between its chance at 0 and 1), for ``qf``: on the lower half ``log
    ff(t) = log p`` and on the upper ``log sf(t) = log(1 - p)``, in ``log
    t``, by false position with the Illinois rule from a bracket doubled
    out from the median life; or from 1, for a life with no median above 0
    (half or more are over at 0, or never are)."""
    lower = shares <= 0.5
    target = np.where(lower, np.log(shares), np.log1p(-shares))

    def gap(log_t: np.ndarray) -> np.ndarray:
        """Increasing in ``log t``, 0 at the time sought."""
        out = np.empty(log_t.shape)
        for half, chance, sign in (lower, ff, 1.0), (~lower, sf, -1.0):
            if half.any():
                with np.errstate(divide="ignore", over="ignore"):
                    t = np.exp(log_t[half])
                    found = np.log(np.asarray(chance(t), dtype=float))
                out[half] = sign * (found - target[half])
        return out

    try:
        median = invert_reliability(lambda t: float(sf(t)), 0.5)
    except ValueError:
        median = 1.0
    lo = np.full(shares.shape, math.log(median or 1.0))
    hi = lo.copy()
    g_lo, g_hi = gap(lo), gap(hi)
    for _ in range(2000):
        down = g_lo > 0.0
        up = g_hi < 0.0
        if not (np.any(down) or np.any(up)):
            break
        lo[down] -= math.log(2.0)
        hi[up] += math.log(2.0)
        g_lo = np.where(down, gap(lo), g_lo)
        g_hi = np.where(up, gap(hi), g_hi)
    else:
        raise ValueError(
            f"qf found no time by which a share {shares[up].max():g} have "
            "failed: too many never fail (some of its parts never do), and "
            f"the reliability never falls below {float(sf(LATE)):.6g}. Ask "
            "for a smaller share."
        )
    # The lower end may still have g_lo == 0 or the upper g_hi == 0.
    side = np.zeros(shares.shape, dtype=int)
    tiny = 4.0 * np.finfo(float).eps
    for _ in range(200):
        open_ = (
            (hi - lo > tiny * np.maximum(1.0, np.abs(hi)))
            & (g_lo != 0.0)
            & (g_hi != 0.0)
        )
        if not np.any(open_):
            break
        with np.errstate(invalid="ignore", divide="ignore"):
            x = hi - g_hi * (hi - lo) / (g_hi - g_lo)
        x = np.where(np.isfinite(x) & (x > lo) & (x < hi), x, 0.5 * (lo + hi))
        x = np.where(open_, x, lo)
        g = gap(x)
        above = open_ & (g > 0.0)
        below = open_ & (g < 0.0)
        hit = open_ & (g == 0.0)
        hi = np.where(above, x, hi)
        lo = np.where(below, x, lo)
        # Illinois: halve the end kept twice running.
        g_lo = np.where(
            below, g, np.where(above & (side == 1), g_lo / 2, g_lo)
        )
        g_hi = np.where(
            above, g, np.where(below & (side == -1), g_hi / 2, g_hi)
        )
        side = np.where(above, 1, np.where(below, -1, side))
        lo = np.where(hit, x, lo)
        hi = np.where(hit, x, hi)
        g_lo = np.where(hit, 0.0, g_lo)
    found = np.where(
        g_lo == 0.0, lo, np.where(g_hi == 0.0, hi, 0.5 * (lo + hi))
    )
    return np.exp(found)


def cumulative_hazard(sf, ff) -> np.ndarray:
    """The cumulative hazard ``-ln R`` from a system's probabilities of
    working ``sf`` and of failing ``ff`` (see ``NonRepairableRBD.Hf``):
    ``-log1p(-F)`` while it is more likely to work than not, so that a
    small one keeps its precision, and ``+inf`` where it cannot work."""
    sf, ff = np.asarray(sf, dtype=float), np.asarray(ff, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(ff < 0.5, -np.log1p(-np.minimum(ff, 0.5)), -np.log(sf))


def hazard_rate(density, sf) -> np.ndarray:
    """The hazard rate of a system from its failure ``density`` and its
    probability of working ``sf``: ``+inf`` where it cannot work."""
    density, sf = np.asarray(density, float), np.asarray(sf, float)
    return np.divide(
        density, sf, out=np.full_like(density, np.inf), where=sf > 0
    )


def mean_given_failure(
    duration: float, failed: float, failing: float
) -> float:
    """The mean time to failure of the systems that fail by ``duration``,
    ``E[T | T <= D] = D - (integral of F from 0 to D) / F(D)``, from the
    integral of the probability of having failed, ``failed``, and that
    probability at the end, ``failing``: from the failures alone, so that
    a small one keeps its precision."""
    return float(duration - failed / failing)


def rate_parts(
    values: SystemValues,
    density_of: Callable[[Any, np.ndarray], np.ndarray],
    x: np.ndarray,
    held: Collection[Any] = (),
) -> Dict[Hashable, np.ndarray]:
    """Each element's part in the rate of change of a system's reliability at
    the times ``x`` (see ``NonRepairableRBD.reliability_rate``), and each
    common-cause group's, under its members' names: how fast the system's
    probability of failing rises with its own (``values.importances``) times
    ``density_of(element, x)``, negated; 0 for an element ``held``. No
    difference of the system's values is taken, which would lose the digits
    of a small part beside a large one, and at the instant a life starts
    would be half of what comes just after."""

    def parts(t: np.ndarray) -> Dict[Hashable, np.ndarray]:
        importances, _, _ = values.importances(*values.elements(t))
        out: Dict[Hashable, np.ndarray] = {}
        for name, importance in importances.items():
            if name in held:
                out[name] = np.zeros(t.shape)
                continue
            fails = density_of(values.element(name), t)
            with np.errstate(invalid="ignore"):
                out[name] = 0.0 - np.reshape(importance, t.shape) * fails
        return out

    out = parts(x)
    # A life starts with an infinite density where its element cannot matter
    # yet: 0 times infinity.
    lost = np.any([np.isnan(part) for part in out.values()], axis=0)
    lost &= ~np.isnan(x)
    if np.any(lost):
        for name, limit in _limits_after(parts, x[lost]).items():
            now = out[name][lost]
            out[name][lost] = np.where(np.isnan(now), limit, now)
    return out


def _limits_after(
    parts: Callable[[np.ndarray], Dict[Hashable, np.ndarray]], x: np.ndarray
) -> Dict[Hashable, np.ndarray]:
    """The limits of ``parts(t)`` from after each time ``t = x``, at which a
    life starts: each goes as a power of the time since, which its values at
    two times next to ``x`` tell. (Next to 0 there are numbers as near as is
    asked for; next to any other time none nearer than the last digit, where
    the power is told less closely.)"""
    step = np.where(x > 0.0, np.spacing(x), 1e-150)
    near, far = parts(x + step), parts(x + 2.0**20 * step)
    close = np.where(x > 0.0, 1e-2, 1e-6)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, part in near.items():
            power = np.log2(far[name] / part) / 20.0
            limit = np.where(power < 0.0, -np.inf, 0.0)
            out[name] = np.where(np.abs(power) < close, part, limit)
    return out


def system_density(parts: Mapping[Hashable, np.ndarray]) -> np.ndarray:
    """A system's failure density from its elements' (and common-cause
    groups') ``parts`` in its reliability's rate of change (see
    ``rate_parts``)."""
    return 0.0 - np.sum(list(parts.values()), axis=0)
