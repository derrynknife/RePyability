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
each element's part of the system's, and the times at which it falls to a
level (a B-life, a quantile), of which there is one search, ``first_times``.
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

from repyability.rbd._degradation import density_by_differences
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    TOLD_TO,
    always_works,
    distribution_name,
    failure_time_scale,
    is_fixed_probability,
    model_hazard,
    nonparametric,
)
from repyability.rbd.helper_classes import (
    PerfectReliability,
    PerfectUnreliability,
    perfect_class,
)
from repyability.rbd.routes import REFUSED
from repyability.utils.checks import is_number, real_array

#: A time past every finite life: what a system's reliability is there, it
#: never loses.
LATE = 1e300
#: How often a time is doubled, looking for one at which a life is down to a
#: reliability, before it is asked whether it ever is: at a time as late as
#: ``LATE`` a life may take seconds to say.
DOUBLINGS = 64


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


def guaranteed(model) -> float:
    """The time by which none of a life have failed, from its
    ``life_edges`` (0 where they say of none)."""
    edges = life_edges(model)
    if edges is None or not len(edges):
        return 0.0
    first = np.min(edges)
    return float(first) if model.ff(np.array([first]))[0] == 0.0 else 0.0


def aged(model) -> Callable:
    """Ages as a life is to be asked of them: one that only rounding tells
    from its ``guaranteed`` time as that time, as many may fail at once
    after it."""
    sure = guaranteed(model)

    def ages(x):
        near = np.abs(np.subtract(x, sure)) <= 1e-12 * sure
        return np.where(near, sure, x)

    return ages if sure > 0.0 else lambda x: x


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


def density_from(
    model, age: float, x: np.ndarray, new: bool = False
) -> np.ndarray:
    """The density of the failure, at the ages ``x``, of a unit that works at
    ``age``, or is ``new`` there (see ``_model_utils.from_age``): its model's
    over the chance of getting to ``age``; and at an age that a float cannot
    tell the chance of getting to, how fast its cumulative hazard rises
    there, times the chance of lasting from ``age`` until then."""
    spent = 0.0 if new else float(model_hazard(model, age))
    by, out = model_hazard(model, x), np.zeros(x.shape)
    if np.isposinf(spent):
        return out  # it fails at once
    told = by <= TOLD_TO
    if told.any():
        out[told] = density(model, x[told]) / math.exp(-spent)
    old = ~told & np.isfinite(by)
    if old.any():
        # (Of the second order: twice the slope over one step less that over
        # two, as ``_slope``.)
        step = 1e-6 * x[old]
        once, twice = (
            model_hazard(model, x[old] + k * step) - by[old] for k in (1, 2)
        )
        rate = np.clip((2.0 * once - 0.5 * twice) / step, 0.0, None)
        out[old] = rate * np.exp(spent - by[old])
    return out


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


class Level(NamedTuple):
    """Reliabilities that a system falls to, ``works``, and the chances of
    its having failed by then, ``fails``, each given as itself: one less the
    other has lost the digits of a small one."""

    works: np.ndarray
    fails: np.ndarray


def reliability_level(target) -> Level:
    """The level of the reliabilities ``target``."""
    works = real_array(target, "target")
    if not np.all((0.0 < works) & (works < 1.0)):
        raise ValueError(
            f"target reliability must be in (0, 1), got {target!r}."
        )
    return Level(works, 1.0 - works)


def percent_failed(x) -> Level:
    """The level at which ``x`` percent of systems have failed."""
    percent = real_array(x, "x")
    if not np.all((0.0 < percent) & (percent < 100.0)):
        raise ValueError(f"x must be a percentage in (0, 100), got {x!r}.")
    return Level((100.0 - percent) / 100.0, percent / 100.0)


def rounding(models: Collection[Any]) -> float:
    """How near to a level, as a share of its chance, the values of a system
    of the ``models`` are at it: where a fit goes in steps, whose values are
    rounded (ten failures' second leaves 0.7999999999999999), a step to the
    level could be passed over for the next."""
    return 1e-9 if any(nonparametric(model) for model in models) else 0.0


def first_times(
    sf: Callable,
    ff: Callable,
    level: Level,
    latest: Optional[float] = None,
    close: float = 0.0,
) -> np.ndarray:
    """The first time at which a life is down to each of a ``level``'s
    reliabilities: 0 where it starts there, and ``inf`` where it is not
    there by ``latest`` (or ever). ``sf`` and ``ff`` give its survival
    function and CDF at an array of times.

    Where at most half have failed by then it is where ``log ff`` reaches
    the log of the chance, and past that where ``log sf`` reaches the
    reliability's, so that both ends keep their digits; ``close`` is how
    near is there (see ``rounding``). In the log of time, it is bracketed by
    halving or doubling, from ``latest`` or 1, and found by Chandrupatla's
    method (1997): inverse quadratic interpolation where the three last
    points allow it, and bisection where they do not, at a step and where
    the reliability stays for a while at the level."""
    works, fails = (np.ravel(side) for side in level)
    early = fails <= 0.5
    goal = np.where(early, np.log(fails), -np.log(works)) - close

    def past(which: np.ndarray, t: np.ndarray) -> np.ndarray:
        """How far past its level each of those of ``which`` is at its time,
        on the log scale: at least 0 once it is there."""
        out, first = np.empty(len(which)), early[which]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if first.any():
                out[first] = np.log(np.asarray(ff(t[first]), dtype=float))
            if not first.all():
                out[~first] = -np.log(np.asarray(sf(t[~first]), dtype=float))
        return out - goal[which]

    out = np.full(len(works), np.inf)
    every = np.arange(len(works))
    at_start = past(every, np.zeros(len(works))) >= 0.0
    out[at_start] = 0.0
    i = every[~at_start]
    # Each one's bracket: x1, the last point tried, and x2 across the time.
    x1 = np.full(len(i), math.log(latest or 1.0))
    f1 = past(i, np.exp(x1))
    x2, f2 = x1.copy(), f1.copy()
    earlier = f1 >= 0.0
    end, doubled = math.log(latest or LATE), 0
    while True:
        if latest is None and doubled == DOUBLINGS:
            # One not there yet may never be: if not by the very end, it is
            # not looked for.
            yet = np.flatnonzero(~(f1 >= 0.0) & ~earlier)
            there = past(i[yet], np.full(len(yet), LATE)) >= 0.0
            x1[yet[~there]] = end
        go = np.where(earlier, f1 >= 0.0, ~(f1 >= 0.0) & (x1 < end))
        if not go.any():
            break
        doubled += 1
        x2[go], f2[go] = x1[go], f1[go]
        x1[go] += np.where(earlier[go], -math.log(2.0), math.log(2.0))
        f1[go] = past(i[go], np.exp(x1[go]))
    found = (f1 >= 0.0) | (f2 >= 0.0)
    i, (x1, x2, f1, f2) = i[found], np.stack([x1, x2, f1, f2])[:, found]
    with np.errstate(all="ignore"):
        part = f1 / (f1 - f2)
    while i.size:
        near = 4.0 * np.finfo(float).eps * np.maximum(1.0, np.abs(x1))
        least = near / np.abs(x2 - x1)
        done = least > 0.5
        out[i[done]] = np.exp(np.where(f1 >= 0.0, x1, x2)[done])
        i, each = i[~done], np.stack([x1, x2, f1, f2, part, least])
        x1, x2, f1, f2, part, least = each[:, ~done]
        # The next point, ``part`` of the way across.
        part = np.where(np.isfinite(part), part, 0.5)
        x = x1 + np.clip(part, least, 1.0 - least) * (x2 - x1)
        f = past(i, np.exp(x))
        same = (f >= 0.0) == (f1 >= 0.0)
        x3, f3 = np.where(same, x1, x2), np.where(same, f1, f2)
        x2, f2 = np.where(same, x2, x1), np.where(same, f2, f1)
        x1, f1 = x, f
        with np.errstate(all="ignore"):
            xi, phi = (x1 - x2) / (x3 - x2), (f1 - f2) / (f3 - f2)
            part = f1 / (f2 - f1) * f3 / (f2 - f3) + (x3 - x1) / (
                x2 - x1
            ) * f1 / (f3 - f1) * f2 / (f3 - f2)
            smooth = (phi**2 < xi) & ((1.0 - phi) ** 2 < 1.0 - xi)
        part = np.where(smooth, part, 0.5)
    return out.reshape(np.shape(level.works))


def time_to(
    sf: Callable,
    ff: Callable,
    level: Level,
    upper_bound: Optional[float] = None,
    close: float = 0.0,
):
    """The first time at which a system's reliability has fallen to each of a
    ``level``'s (see ``first_times``; a float for one), refusing one that it
    starts below or never falls to, or not by ``upper_bound``."""
    if upper_bound is not None and not 0.0 < upper_bound < math.inf:
        raise ValueError(
            "upper_bound must be a time above 0 by which the reliability is "
            f"down to the target, got {upper_bound!r}."
        )

    def left(t: float) -> float:
        return float(np.ravel(sf(np.array([t])))[0])

    times = first_times(sf, ff, level, upper_bound, close)
    if np.any(times == 0.0):
        works, fails = left(0.0), float(np.ravel(ff(np.zeros(1)))[0])
        # (To rounding: a target may be the reliability at 0 itself.)
        below = np.where(
            level.fails <= 0.5,
            fails > level.fails * (1.0 + 1e-12),
            works < level.works * (1.0 - 1e-12),
        )
        if np.any(below):
            raise ValueError(
                f"target reliability {np.max(level.works):.15g} exceeds the "
                f"system reliability at t=0 ({works:.6g}); it is never "
                "reached."
            )
    if np.any(np.isinf(times)):
        lowest = f"target reliability {np.min(level.works):.15g}"
        if upper_bound is not None:
            raise ValueError(
                f"{lowest} is not reached by upper_bound={upper_bound:g}, "
                f"where the system reliability is {left(upper_bound):.6g}: "
                "give a later one, or none for it to be found."
            )
        raise ValueError(
            f"{lowest} is never reached: the system reliability never falls "
            f"below {left(LATE):.6g} (a part of the system never fails)."
        )
    return float(times) if times.ndim == 0 else times


def failed_by(
    sf: Callable,
    ff: Callable,
    shares: np.ndarray,
    left: Optional[np.ndarray] = None,
) -> np.ndarray:
    """The first times by which the ``shares`` have failed of a life (see
    ``first_times``): ``inf`` for one that never does, as for a share of 1.
    So much is ``left`` by then, one less the shares, to be given where few
    are, as a share next to 1 does not tell how few."""
    left = 1.0 - shares if left is None else left
    times = np.where(left > 0.0, 0.0, np.inf)
    some = (shares > 0.0) & (left > 0.0)
    times[some] = first_times(sf, ff, Level(left[some], shares[some]))
    return times


def quantiles(sf: Callable, ff: Callable, p):
    """The first times by which the shares ``p`` have failed of a life (see
    ``first_times``), for its ``qf``: a float for one, and ``inf`` for a
    share of 1."""
    given = np.asarray(p, dtype=float)
    shares = given.ravel()
    if not np.all((shares >= 0.0) & (shares <= 1.0)):
        raise ValueError(
            "qf takes shares failed in [0, 1] (a probability of failing by "
            f"the time); got {p!r}."
        )
    times = failed_by(sf, ff, shares)
    never = np.isinf(times) & (shares < 1.0)
    if np.any(never):
        left = float(np.ravel(sf(np.array([LATE])))[0])
        raise ValueError(
            f"qf found no time by which a share {np.max(shares[never]):g} "
            "have failed: too many never fail (some of its parts never do), "
            f"and the reliability never falls below {left:.6g}. Ask for a "
            "smaller share."
        )
    return times.item() if given.ndim == 0 else times.reshape(given.shape)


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
