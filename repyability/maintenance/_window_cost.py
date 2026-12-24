"""A part's cost over a window from its state now, with its spread (UC-8
of this package's ``README.md``).

One part, renewed as new at every failure (at its ``unplanned_cost``) and
by a policy (at its ``planned_cost``), in no time either way. From its
state now (its age, and for block replacement how far it is into the
interval), the cost over a window ``[0, W)`` is ``cu N_f + cp N_p``, with
``N_f`` the failures and ``N_p`` the planned replacements in the window.
Everything follows from the joint distribution of the two counts: the
mean, the standard deviation, the percentiles, the chance of exceeding a
budget. An event at exactly ``W`` falls in the next window, as for
[`RepairableRBD.expected_events`][repyability.RepairableRBD.expected_events].
``_window_counts`` gives the counts themselves, for a part or a fleet
(UC-98): ``counted`` works them out for both, and prices come after.

**Cycles.** The policies renew the part, so its history is a run of
cycles, each ending in a failure or a planned replacement. Under age
replacement at ``T`` a new part's cycle ends in a failure before ``T``
(sub-distribution ``G(x) = F(min(x, T))``, mass ``q = F(T)``) or in a
planned replacement at exactly ``T`` (chance ``p = R(T)``). The part in
now, ``a`` old, has a first cycle of its own: a failure before ``tau =
T - a``, ``G_1(x) = 1 - S(min(x, tau))`` with ``S(u) = R(a + u) /
R(a)``, or a planned replacement at ``tau`` (chance ``p_1 = S(tau)``; a
part at or past ``T`` is replaced at once, ``tau = 0``). Run to failure is
``T`` infinite: no planned replacement.

**The counts.** A planned cycle has a fixed length, so the time taken by
``i`` failure cycles and ``j`` planned ones is the failure cycles' total
plus ``j T``, whatever their order: the ``C(i + j - 1, j)`` orders of the
later cycles share one distribution. With ``A_i`` the distribution
function of the first failure cycle plus ``i - 1`` new ones, and ``B_i``
of ``i`` new failure cycles (both sub-distributions), the chance that a
total ``U`` of cycles ends before ``y`` and the next cycle runs past it is
``Q[K](y) = K(y) - K'(y) - p K(y - T)``, ``K'`` the next of the sequence,
and::

    P(0, 0)     = S(W)                                   (W <= tau)
    P(0, j)     = p_1 p^(j-1) R(z)                       (0 < z <= T)
    P(i, j)    += C(i - 1 + j, j) p^j Q[A_i](W - j T)     (i >= 1)
    P(i, j)    += C(i + j - 1, i) p_1 p^(j-1) Q[B_i](z)   (i, j >= 1)

with ``z = W - tau - (j - 1) T``. Under block replacement every ``T``, the
planned replacements fall at fixed times, so ``N_p`` is known, and the
part runs to failure between them, from new after each: ``N_f`` is the
sum of independent counts, one for each stretch between planned
replacements (the first from the part's age), each from run to failure,
and its distribution their convolution. The times need not be even
(``ReplacementsAt``: a service's dates on the part's clock).

**Numerically.** ``A_i`` and ``B_i`` are worked out on a grid of step
``h`` sized from the lives (``_STEPS_PER_SPREAD`` steps per interquartile
range of the life new and of the part's life left, at least
``_MIN_STEPS`` over the span and at most ``_MAX_STEPS``; never in
absolute time): ``K_(i+1)(x) = integral of K_i(x - u) dG(u)``, with the
exact increments of ``G`` over each cell and ``K_i`` averaged over the
cell (the trapezoidal rule in the measure), whose error falls as ``h **
2``; each step is one convolution by FFT. ``A_1`` and ``B_1`` are taken
exactly, and the others between grid points linearly. The sequences stop
when what is left is below ``_TAIL``. The same is worked out with a step
of ``2 h``, and ``precision`` is the largest difference of a probability
between the two (about three times the error at ``h``), plus the mass
the counts leave out.

**Many intervals.** With thousands of the policy's intervals in the span,
a failure can come after any of thousands of planned replacements: a tail
too small to follow counts once for every order, and the chance ``q`` of
a failure in one interval may itself be tiny. So with more than
``_INTERVALS`` of them the grid is the interval's own: a whole number of
steps an interval (``_STEPS_PER_SPREAD`` at least), so that every planned
replacement falls on it, over as long as the failure cycles' totals last
(``i`` of them never more than ``i T``). ``A_i`` and ``B_i`` are kept
divided by ``q ** i``, their whole chance, which would underflow, and
followed until the chance of ``i`` failures, over every order, is below
``_TAIL``; orders whose totals have all ended are a binomial's tail
(``_New.more``, ``_Cycles.renewals``). The work then goes with the
failures there can be, not with the planned replacements.

**A calendar policy** (a ``CalendarPolicy``: at each opportunity, replace
the part if it is at least that time's threshold age) prices its planned
replacements by kind of opportunity and starts each cycle at a time of
its own: ``_window_calendar`` works it out.

**On condition** (``InspectionRounds``: inspections at given times find a
warning that comes a given time before a failure, and the part is changed
then): what a part meets depends on when it was put in, so no two cycles
share a distribution: ``_inspection_counts`` works it out.

**Serviced** (``ServicesAt``: services at given times take some of the
unit's age away and replace nothing): so too, and a failure can then be one
repaired in place, which renews nothing: ``_serviced_counts``.

**Simulated** (``method="simulate"``): the part's cycles drawn, seeded,
from its life (the part's life left from its age first), as a check, with
each probability's share of the simulations.
"""

import math
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, partial
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
from scipy.special import betainc, gammaln

from repyability.maintenance._at_times import AtTimes, in_windows
from repyability.maintenance._dead_on_arrival import (
    dead_share,
    or_one_more,
    with_dead,
    working,
)
from repyability.maintenance._decisions import _survival_at
from repyability.maintenance._options import require_life
from repyability.rbd._common import _cdf_values
from repyability.rbd._model_utils import reached, require_told
from repyability.rbd._sampling import lives_left, stream_sampler
from repyability.rbd.results import _ResultMapping
from repyability.rbd.routes import Refused
from repyability.utils import checks

#: Grid steps per interquartile range of a life, at least over the span,
#: and at most (see the module's docstring).
_STEPS_PER_SPREAD = 200
_MIN_STEPS = 2_000
_MAX_STEPS = 2**16
#: The sequences of counts stop when the chance of more is below this.
_TAIL = 1e-13
#: The most failures in a window the numerical route follows.
_MAX_COUNT = 5_000
#: With more of the policy's intervals than this in the span, the grid is
#: the interval's own (see the module's docstring).
_INTERVALS = 30
#: A planned replacement within this share of its interval of a window's
#: edge is at the edge: the two times are sums and multiples of their own,
#: each rounded.
_ROUND = 1e-7
#: The simulations by default.
_SIMULATIONS = 10_000
#: The percentiles reported by default.
LEVELS = (10.0, 50.0, 90.0)

RUN_TO_FAILURE = "run to failure"
AGE = "age replacement"
BLOCK = "block replacement"
CALENDAR = "calendar"
ON_CONDITION = "on condition"
SERVICED = "serviced"


@dataclass
class CostDistribution(_ResultMapping):
    """What a part's maintenance costs over a window from its state now,
    and how widely that can vary: returned by
    [`NonRepairable.cost_distribution`][repyability.NonRepairable.cost_distribution].

    The cost over the window is the failures in it at the unplanned cost
    plus the planned replacements at the planned cost, so it comes in
    steps: ``costs`` lists every amount it can be and
    ``cost_probabilities`` the chance of each, from which the mean, the
    spread, the percentiles and the chance of exceeding a budget follow.
    ``probabilities[i, j]`` is the chance of exactly ``i`` failures and
    ``j`` planned replacements.

    Attributes
    ----------
    start : float
        When the window starts, from now (0 for
        [`cost_distribution`][repyability.NonRepairable.cost_distribution]).
    window : float
        The window's length.
    policy : str
        ``"run to failure"``, ``"age replacement"``, ``"block
        replacement"``, ``"calendar"`` (a
        [`CalendarPolicy`][repyability.CalendarPolicy]) or ``"on
        condition"`` (changed when one of the
        [`InspectionRounds`][repyability.InspectionRounds] finds its
        warning).
    every : float or None
        The interval of age or block replacement (None otherwise, block
        replacement at given times included).
    age : float
        The part's age now.
    since_renewal : float or None
        For block replacement, how far into the interval the part is now.
    unplanned_cost : float
        What a failure costs.
    planned_cost : float or None
        What a planned replacement costs, on condition one on a warning
        (None for run to failure, and for a calendar policy, whose price
        depends on the opportunity: ``kind_prices``).
    method : str
        ``"numerical"`` (worked out on a grid, to ``precision``) or
        ``"simulated"``.
    probabilities : numpy.ndarray
        The chance of each number of failures (rows, from 0) and of
        planned replacements (columns, from 0).
    failure_probabilities : numpy.ndarray
        The chance of each number of failures, from 0.
    planned_probabilities : numpy.ndarray
        The chance of each number of planned replacements, from 0.
    costs : numpy.ndarray
        Every cost the window can have, cheapest first.
    cost_probabilities : numpy.ndarray
        The chance of each of ``costs``.
    mean : float
        The expected cost.
    standard_deviation : float
        The cost's standard deviation.
    expected_failures : float
        The expected number of failures.
    expected_planned : float
        The expected number of planned replacements.
    levels : tuple of float
        The percentiles of ``percentiles``, from 0 to 100.
    percentiles : numpy.ndarray
        The cost at each of ``levels``: the least cost not exceeded with
        at least that chance.
    budget : float or None
        The budget given, if any.
    probability_above_budget : float or None
        The chance the cost exceeds ``budget``.
    precision : float or None
        For the numerical route, the largest error of any probability
        (estimated, see the guide); None when simulated.
    standard_error : float or None
        For a simulation, the standard error of ``mean``; None otherwise.
    n_simulations : int or None
        The number of simulations, or None.
    kinds : tuple of str or None
        For a calendar policy, the kinds of planned replacement it makes
        in the window (its opportunities' names, ``"anytime"`` for a day
        with none), in the order of ``kind_prices``; None otherwise.
    kind_prices : tuple of float or None
        For a calendar policy, the price of a planned replacement of each
        of ``kinds``.
    kind_outcomes : list of dict or None
        For a calendar policy, each outcome with a chance of at least
        1e-12, by kind: ``{"failures": i, "planned": {kind: count},
        "cost": ..., "probability": ...}``, most likely first (what
        ``outcomes()`` returns).

    Examples
    --------
    See
    [`NonRepairable.cost_distribution`][repyability.NonRepairable.cost_distribution].
    """

    start: float
    window: float
    policy: str
    every: Optional[float]
    age: float
    since_renewal: Optional[float]
    unplanned_cost: float
    planned_cost: Optional[float]
    method: str
    probabilities: np.ndarray
    failure_probabilities: np.ndarray
    planned_probabilities: np.ndarray
    costs: np.ndarray
    cost_probabilities: np.ndarray
    mean: float
    standard_deviation: float
    expected_failures: float
    expected_planned: float
    levels: Tuple[float, ...]
    percentiles: np.ndarray
    budget: Optional[float]
    probability_above_budget: Optional[float]
    precision: Optional[float]
    standard_error: Optional[float]
    n_simulations: Optional[int]
    kinds: Optional[Tuple[str, ...]] = None
    kind_prices: Optional[Tuple[float, ...]] = None
    kind_outcomes: Optional[List[Dict[str, Any]]] = None

    def percentile(self, q: float) -> float:
        """The cost at the ``q``-th percentile: the least cost not
        exceeded with a chance of at least ``q`` / 100.

        Parameters
        ----------
        q : float
            The percentile, from 0 to 100.
        """
        return _percentile(self.costs, self.cost_probabilities, _level(q))

    def probability_above(self, budget: float) -> float:
        """The chance the cost exceeds ``budget``.

        Parameters
        ----------
        budget : float
            The cost to exceed.
        """
        return _above(self.costs, self.cost_probabilities, _budget(budget))

    def outcomes(self) -> list:
        """Each outcome with a chance of at least 1e-12, most likely
        first: ``[{"failures": i, "planned": j, "cost": ..., "probability":
        ...}]``; for a calendar policy, ``"planned"`` is a count by kind,
        ``{kind: count}``."""
        if self.kind_outcomes is not None:
            return list(self.kind_outcomes)
        rows, cols = np.nonzero(self.probabilities >= 1e-12)
        out = [
            {
                "failures": int(i),
                "planned": int(j),
                "cost": float(self._cost(i, j)),
                "probability": float(self.probabilities[i, j]),
            }
            for i, j in zip(rows, cols)
        ]
        return sorted(out, key=lambda o: -o["probability"])

    def _cost(self, i, j):
        return self.unplanned_cost * i + (self.planned_cost or 0.0) * j


# -- inputs -------------------------------------------------------------------


def _number(value, name: str, strict: bool = False) -> float:
    ok = (
        checks.is_number(value)
        and math.isfinite(float(value))
        and (float(value) > 0.0 if strict else float(value) >= 0.0)
    )
    if not ok:
        bound = "more than 0" if strict else "at least 0"
        raise ValueError(f"{name} must be a number, {bound}; got {value!r}.")
    return float(value)


def _level(q) -> float:
    if not (checks.is_number(q) and 0.0 <= float(q) <= 100.0):
        raise ValueError(
            f"A percentile must be a number from 0 to 100; got {q!r}."
        )
    return float(q)


def _budget(budget) -> float:
    if not (checks.is_number(budget) and not math.isnan(float(budget))):
        raise ValueError(f"budget must be a number; got {budget!r}.")
    return float(budget)


class _Plan(NamedTuple):
    """The policy and the part's state, checked."""

    policy: str
    every: float  # inf but for age and block replacement
    age: float
    since: Optional[float]  # block replacement only
    calendar: Any = None  # a calendar policy's CalendarPolicy
    # What is done at given times: the inspections on condition, a serviced
    # unit's services, or block replacement's replacements where they are
    # not every ``every``.
    at: Optional[AtTimes] = None
    # What a planned replacement costs, where the policy has them at one
    # price (a calendar policy's depends on the opportunity) and it is asked.
    price: Optional[float] = None


def _plan(
    part,
    every,
    resets,
    age,
    since_renewal,
    calendar=None,
    priced=True,
    at: Optional[AtTimes] = None,
) -> _Plan:
    """The policy from ``every`` and ``resets`` (as ``renewal_forecast``
    takes them), ``calendar`` or ``at``, and the part's state, checked;
    ``priced`` where the planned replacements are to be priced."""
    age = _number(age, "age")
    if at is not None:
        others = (every, resets, since_renewal, calendar)
        if any(given is not None for given in others):
            raise ValueError(at._ALONE)
        if at._POLICY == SERVICED:
            require_told(part.reliability, 0.0, age, "The unit")
        price = at._price(part) if priced else None
        return _Plan(at._POLICY, math.inf, age, None, at=at, price=price)
    if calendar is not None:
        from repyability.maintenance._window_calendar import check_policy

        if not (every is None and resets is None and since_renewal is None):
            raise ValueError(
                "A calendar policy says when to replace by its thresholds "
                "at its opportunities: give no every, resets or "
                "since_renewal with calendar."
            )
        check_policy(part, calendar)
        return _Plan(CALENDAR, math.inf, age, None, calendar)
    if every is None:
        if resets is not None or since_renewal is not None:
            raise ValueError(
                "Run to failure (no every given) has no interval: give "
                "resets and since_renewal only with every."
            )
        return _Plan(RUN_TO_FAILURE, math.inf, age, None)
    every = _number(every, "every", strict=True)
    if not isinstance(resets, bool):
        raise TypeError(
            "resets must be True (age replacement: each interval starts at "
            "the last replacement, planned or not) or False (block "
            "replacement: the planned replacements keep to fixed times); "
            f"got {resets!r}."
        )
    if priced and not hasattr(part, "cp"):
        raise ValueError(
            "A policy with planned replacements needs the part's "
            "planned_cost: give NonRepairable(..., planned_cost=...)."
        )
    price = float(part.cp) if priced else None
    if resets:
        if since_renewal is not None:
            raise ValueError(
                "Age replacement counts its interval from the last "
                "replacement, which is the part's age: give no "
                "since_renewal."
            )
        return _Plan(AGE, every, age, None, price=price)
    since = age if since_renewal is None else since_renewal
    since = _number(since, "since_renewal")
    if since >= every:
        raise ValueError(
            f"The part is {since:g} into an interval of {every:g}: a "
            "planned replacement is due now or past. Give a time into the "
            "interval less than every."
        )
    return _Plan(BLOCK, every, age, since, price=price)


def _check_part(part, priced: bool = True) -> None:
    """The part's life must have a survival function, in closed form or, a
    standby arrangement's, worked out, and it must be replaced in no time;
    ``priced`` where its failures are to be priced."""
    if priced and not hasattr(part, "cu"):
        raise Refused(
            "The cost over a window needs the part's unplanned_cost: give "
            "NonRepairable(..., unplanned_cost=...)."
        )
    arrangement = part.model_parameterization == "standby"
    if not arrangement or part.reliability.is_simulated:
        require_life(part, "The counts over a window need")
    replace = float(np.ravel(part.time_to_replace.mean())[0])
    if replace != 0.0:
        raise Refused(
            "The counts over a window take a replacement as done in no "
            f"time, and this part takes {replace:g} on average: give a part "
            "replaced in no time (time_to_replace None or 'instant')."
        )


# -- the lives ----------------------------------------------------------------


class _Life:
    """The part's survival function, new and from its age now, of one that
    works as it is put in (``_dead_on_arrival``)."""

    def __init__(self, part, age: float):
        self.part, self.model = part, working(part.reliability)
        self.sf = partial(_survival_at, self.model)
        self.age = age
        self.base = float(np.ravel(self.sf(age))[0])
        if not reached(self.base):
            raise ValueError(
                f"The life gives no chance of a part working at age {age:g}."
            )

    def new(self) -> "_Life":
        """A new part's life."""
        return _Life(self.part, 0.0)

    def R(self, x) -> np.ndarray:
        """The new part's survival function, ``R(x)``."""
        x = np.asarray(x, dtype=float)
        return np.asarray(self.sf(x), dtype=float).reshape(x.shape)

    def F(self, x) -> np.ndarray:
        """A new part's chance of having failed by ``x``, to its own digits."""
        return _cdf_values(self.model, np.asarray(x, dtype=float))

    def fails(self, u, v) -> np.ndarray:
        """A new part's chance of failing between the ages ``u`` and ``v``,
        from whichever of ``F`` and ``R`` keeps its digits."""
        by = self.F(v)
        return np.where(by < 0.5, by - self.F(u), self.R(u) - self.R(v))

    def S(self, u) -> np.ndarray:
        """The part's in now: ``S(u) = R(age + u) / R(age)``."""
        u = np.asarray(u, dtype=float)
        return self.R(self.age + u) / self.base


def _quantile(survival, level: float, start: float) -> Optional[float]:
    """The time at which ``survival`` falls to ``level``, by bisection
    (None if it never does)."""
    high = start
    for _ in range(400):
        if float(survival(high)) <= level:
            break
        high *= 2.0
    else:
        return None
    low, middle = 0.0, 0.5 * high
    while low < middle < high:
        if float(survival(middle)) <= level:
            high = middle
        else:
            low = middle
        middle = 0.5 * (low + high)
    return high


def _spread(survival, start: float) -> Optional[float]:
    """The interquartile range of a life given by its survival function."""
    lower = _quantile(survival, 0.75, start)
    upper = _quantile(survival, 0.25, start)
    if lower is None or upper is None or not upper > lower:
        return None
    return upper - lower


class _Mesh(NamedTuple):
    """The grid the failure cycles' totals are worked out on: its step
    and, where the span holds ``many`` of the policy's intervals, the span
    and how far the totals are followed."""

    h: float
    span: float = math.inf
    reach: float = math.inf

    @property
    def many(self) -> bool:
        return math.isfinite(self.reach)


def _mesh(life: _Life, part, T: float, span: float, cache: dict) -> _Mesh:
    """The grid for windows over ``span`` under age replacement at ``T``
    (``inf``: run to failure): ``_STEPS_PER_SPREAD`` steps per
    interquartile range of the life new and of the part's life left, from
    ``_MIN_STEPS`` to ``_MAX_STEPS`` steps over the span. With more than
    ``_INTERVALS`` intervals in the span, as many steps an interval at
    least, and only to where the totals of the most failures there can be
    have all ended. (``cache`` keeps the new life's range.)"""
    from repyability.rbd._model_utils import failure_time_scale

    scale = failure_time_scale(part.reliability)
    if not (math.isfinite(scale) and scale > 0.0):
        scale = span
    if "spread" not in cache:
        cache["spread"] = _spread(life.R, scale)
    spreads = [cache["spread"], _spread(life.S, scale), span]
    step = min(s for s in spreads if s is not None) / _STEPS_PER_SPREAD
    if span <= _INTERVALS * T:
        return _Mesh(min(max(step, span / _MAX_STEPS), span / _MIN_STEPS))
    # The chance of ``i`` failures or more is at most that of ``i`` before
    # one more planned replacement than the span has room for.
    i = np.arange(1, _MAX_COUNT + 1)
    rare = betainc(i, span // T + 1, 1.0 - float(life.R(T))) < _TAIL
    reach = min(span, (float(i[rare][0]) + 3) * T) if rare.any() else span
    steps = min(T / min(step, T / _STEPS_PER_SPREAD), _MAX_STEPS * T / reach)
    # (An even number an interval: it ends on the coarser grid too.)
    return _Mesh(T / (2 * math.ceil(steps / 2)), span, reach)


class _Grid:
    """A grid ``0, h, ..., n h`` covering a span, and the convolutions of
    distribution functions on it."""

    def __init__(self, h: float, span: float):
        self.h = h
        self.n = int(math.ceil(span / h - 1e-9))
        self.x = h * np.arange(self.n + 1)
        self.size = 1 << int(math.ceil(math.log2(2 * (self.n + 1))))

    def kernel(self, G: np.ndarray) -> np.ndarray:
        """The transform of the cell weights for ``K -> integral of
        K(x - u) dG(u)``: each cell's exact increment of ``G``, ``K``
        averaged over the cell (``c_k = (dG_k + dG_(k-1)) / 2``)."""
        dG = np.diff(G)
        c = np.zeros(self.n + 1)
        c[:-1] += 0.5 * dG
        c[1:] += 0.5 * dG
        return np.fft.rfft(c, self.size)

    def convolve(self, K: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """``integral of K(x - u) dG(u)`` at the grid points, for a ``K``
        that is 0 at 0."""
        out = np.fft.irfft(np.fft.rfft(K, self.size) * kernel, self.size)
        return np.clip(out[: self.n + 1], 0.0, None)

    def at(self, K: np.ndarray, y) -> np.ndarray:
        """``K`` at the times ``y``, linearly between grid points, 0 before
        0."""
        return np.interp(y, self.x, K, left=0.0, right=K[-1])


def _powers(
    grid: _Grid,
    first: np.ndarray,
    kernel: np.ndarray,
    count: Optional[int] = None,
) -> list:
    """``first``, then each convolved once more: ``count`` of them or, by
    default, until the last is below ``_TAIL``."""
    out = [first]
    while len(out) < count if count else out[-1][-1] >= _TAIL:
        if len(out) > _MAX_COUNT:
            raise _too_many()
        out.append(grid.convolve(out[-1], kernel))
    return out


def _too_many() -> NotImplementedError:
    return NotImplementedError(
        f"More than {_MAX_COUNT} failures in the window are likely: the "
        "numerical route stops there. Use method='simulate'."
    )


def _weight(m, k, p: float, extra: float = 1.0, log_more: float = 0.0):
    """``C(m, k) p^(m - k) extra exp(log_more)``, for arrays ``m``, ``k``
    (from logs)."""
    m = np.asarray(m, dtype=float)
    k = np.asarray(k, dtype=float)
    j = m - k
    if p == 0.0:
        return np.where(j == 0, extra, 0.0)
    log = gammaln(m + 1) - gammaln(k + 1) - gammaln(j + 1) + j * math.log(p)
    return extra * np.exp(log + log_more)


def _planned_before(edge: float, first: float, T: float) -> int:
    """How many of the planned replacements at ``first``, ``first + T``,
    ... come before ``edge``: one at the edge falls after it."""
    if math.isinf(T):
        return 0
    return max(int(math.ceil((edge - first) / T - _ROUND)), 0)


def past_due(plan: _Plan, times, stood) -> np.ndarray:
    """The ends to give windows that end at ``times`` on the part's clock,
    those it has ``stood`` at since before the window's end just past a
    planned replacement due there: it was done as the clock stopped, in the
    window, where one due as a window ends is in the next."""
    if plan.policy == CALENDAR:
        from repyability.maintenance._window_calendar import grid_step

        return np.where(
            stood, times + _ROUND * grid_step(plan.calendar), times
        )
    if math.isinf(plan.every):
        return times
    since = plan.age if plan.since is None else plan.since
    intervals = (times + since) / plan.every
    due = np.abs(intervals - np.rint(intervals)) <= _ROUND
    return np.where(stood & due, times + 2.0 * _ROUND * plan.every, times)


# -- run to failure and age replacement ---------------------------------------


class _New:
    """New parts' failure cycles under age replacement at ``T`` (``inf``:
    run to failure), whatever the age of the part in now: the chance ``p``
    that a cycle ends in a planned replacement instead, and ``B[i - 1]``,
    the distribution function of ``i`` of them on ``grid``, over ``[0,
    horizon]``, divided by ``unit ** i`` (their whole chance, ``q ** i``,
    with many intervals in the span; 1 otherwise)."""

    def __init__(self, life: _Life, T: float, mesh: _Mesh, horizon: float):
        self.R, self.T, self.mesh, self.horizon = life.R, T, mesh, horizon
        self.life = life
        self.p = 0.0 if math.isinf(T) else float(life.R(T))
        self.q = 1.0 if math.isinf(T) else float(self.G(T))
        self.unit = self.q if mesh.many and self.q > 0.0 else 1.0
        self.grid = _Grid(mesh.h, horizon)
        first = self.G(self.grid.x) / self.unit
        self.kernel = self.grid.kernel(first)
        if not mesh.many:
            self.B = _powers(self.grid, first, self.kernel)
            return
        self.B = [first]
        while self.more(len(self.B), mesh.span) >= _TAIL:
            if len(self.B) > _MAX_COUNT:
                raise _too_many()
            self.B.append(self.grid.convolve(self.B[-1], self.kernel))

    def G(self, x) -> np.ndarray:
        """A new part's failure cycle: ``F(min(x, T))``."""
        return self.life.F(np.minimum(x, self.T))

    def total(self, sequence: list, exact, i: int, y) -> np.ndarray:
        """The ``i``-th of ``sequence`` at the times ``y``: the first
        exactly, the others from the grid (0 past the sequence's end)."""
        y = np.asarray(y, dtype=float)
        if i == 1:
            first = exact(np.maximum(y, 0.0)) / self.unit
            return np.where(y > 0.0, first, 0.0)
        if i > len(sequence):
            return np.zeros(y.shape)
        return self.grid.at(sequence[i - 1], y)

    def of(self, i: int, y) -> np.ndarray:
        """``B_i(y) / unit ** i``."""
        return self.total(self.B, self.G, i, y)

    def weight(self, m, k, i, extra: float = 1.0) -> np.ndarray:
        """``_weight`` of the orders, times ``unit ** i``."""
        return _weight(m, k, self.p, extra, i * math.log(self.unit))

    def more(self, i: int, end: float) -> float:
        """The chance of ``i`` failures or more by ``end``, from new: the
        ``i``-th comes after ``j`` planned replacements, whatever their
        order. While ``end - j T`` is past ``i T`` it is sure to be in
        time, and those ``j`` are a binomial's tail."""
        planned = int(end // self.T)
        sure = max(planned - i, 0)
        j = np.arange(sure, planned + 1)
        in_time = self.of(i, end - j * self.T)
        chance = float(self.weight(i - 1 + j, i - 1, i) @ in_time)
        return chance + (float(betainc(i, sure, self.q)) if sure else 0.0)

    def most(self, end: float) -> int:
        """The failures by ``end``, from new, with a chance below
        ``_TAIL``."""
        i = 1
        while self.more(i, end) >= _TAIL:
            i += 1
        return i


def _new_parts(
    life: _Life, T: float, mesh: _Mesh, horizon: float, cache: dict
) -> _New:
    """New parts' cycles over ``[0, horizon]``, the last worked out on
    each grid kept in ``cache``: parts of different ages share them, a
    window at a time."""
    new = cache.get(("new", mesh.h))
    if new is None or new.horizon != horizon:
        new = cache[("new", mesh.h)] = _New(life, T, mesh, horizon)
    return new


class _Cycles:
    """The part's cycles under age replacement at ``T`` (``inf``: run to
    failure) from its age, over ``new``'s: the time ``tau`` to its own
    planned replacement and the chance ``p1`` of reaching it, and ``A[i -
    1]``, the distribution function of its own failure cycle and ``i - 1``
    new ones, kept as ``new.B`` is."""

    def __init__(self, life: _Life, new: _New):
        self.life, self.new = life, new
        self.T, self.h, self.p = new.T, new.mesh.h, new.p
        self.tau = max(new.T - life.age, 0.0)
        if self.tau == 0.0:
            self.p1 = 1.0  # at or past the age: replaced at once
        elif math.isinf(self.tau):
            self.p1 = 0.0
        else:
            self.p1 = float(life.S(self.tau))

    @cached_property
    def A(self) -> list:
        """(Needed only for a window that starts later.)"""
        new = self.new
        first = self.G1(new.grid.x) / new.unit
        count = len(new.B) + 1 if new.mesh.many else None
        return _powers(new.grid, first, new.kernel, count)

    def G1(self, x) -> np.ndarray:
        """The failure cycle of the part in now: ``1 - S(min(x, tau))``."""
        if self.tau == 0.0:
            return np.zeros(np.shape(x))
        return 1.0 - self.life.S(np.minimum(x, self.tau))

    def renewals(self, s) -> np.ndarray:
        """``M_c(s)``: the expected number of renewals in ``[0, s]`` after
        at least one failure (the others are the planned replacements'
        chain from now, at ``tau + k T``)."""
        s = np.asarray(s, dtype=float)
        new, T = self.new, self.T
        A, B = self.A, new.B
        planned = 0 if math.isinf(T) else int(s.max() // T) + 2
        # With this many planned or fewer, every total has ended by ``s``:
        # those are binomials' tails.
        sure = int(max(s.min() - new.mesh.reach, 0.0) // T)
        j = np.arange(sure, planned + 1)
        later = j > 0
        n = j[later]
        from_now = s - (j * T if planned else np.zeros(1))[:, None]
        from_chain = s - (self.tau + (n - 1) * T)[:, None]
        counts = np.arange(1, max(len(A), len(B)) + 1)[:, None]
        own = new.weight(counts - 1 + j, counts - 1, counts)
        chain = new.weight(counts + n - 1, counts, counts, self.p1)
        out = np.zeros(s.shape)
        for i in range(1, len(counts) + 1):
            if sure:
                out += betainc(i, sure, new.q) * A[i - 1][-1]
            if sure > 1 and i <= len(B):
                tail = betainc(i + 1, sure - 1, new.q) * B[i - 1][-1]
                out += self.p1 / new.unit * tail
            rows = np.zeros((len(j), 2, len(s)))
            total = new.total(A, self.G1, i, from_now)
            rows[:, 0] = own[i - 1][:, None] * total
            if self.p1 > 0.0:
                total = new.total(B, new.G, i, from_chain)
                rows[later, 1] = chain[i - 1][:, None] * total
            for row in rows.reshape(-1, len(s)):
                out += row
        return out


class _First:
    """The first event at or after ``start``: its time from ``start`` as a
    failure (``exact_failed(x)`` and, from a renewal after a failure,
    ``later_failed(grid)``: sub-distribution functions) or a planned
    replacement (``atoms``, each time and chance, and ``planned(x)``, the
    rest, continuous)."""

    def __init__(self, cycles: _Cycles, start: float):
        c, e = cycles, start
        life, T = c.life, c.T
        self.cycles, self.start = c, e
        self.pieces = []  # (chance, age at start, cap): exact failures
        self.atoms = []  # (time from start, chance)
        self.before = _planned_before(e, c.tau, T)  # of the chain from now
        if self.before == 0:  # the part in now, never renewed
            end = life.age + c.tau
            self.pieces.append((1.0 / life.base, min(life.age + e, end), end))
            if not math.isinf(c.tau):
                self.atoms.append((max(c.tau - e, 0.0), c.p1))
        else:  # the last of the planned chain from now
            k = self.before - 1
            u = min(e - (c.tau + k * T), T)
            chance = c.p1 * c.p**k
            self.pieces.append((chance, u, T))
            self.atoms.append((T - u, chance * c.p))
        # Renewals after a failure, by the age ``u`` they leave at start:
        # cells of the grid, each at its middle.
        reach = min(T, e)
        self.cells = None
        if reach > 0.0:
            n = int(math.ceil(reach / c.h - 1e-9))
            u = np.minimum(c.h * np.arange(n + 1), reach)
            M = c.renewals(np.append(e - u, max(e - T, 0.0)))
            M, self.low = M[:-1], float(M[-1])
            self.mass = np.maximum(M[:-1] - M[1:], 0.0)
            self.middle = c.h * (np.arange(n) + 0.5)
            self.cells = n

    def exact_failed(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        fails = self.cycles.life.fails
        out = np.zeros(x.shape)
        for chance, u, cap in self.pieces:
            out += chance * fails(u, np.minimum(u + x, cap))
        return out

    def later_failed(self, grid: _Grid) -> np.ndarray:
        """The failures from the renewals after a failure, at the grid's
        points, by FFT (each cell's mass at its middle age)."""
        if not self.cells:
            return np.zeros(grid.n + 1)
        c = self.cycles
        R = c.life.R
        n = self.cells
        ages = c.h * (np.arange(n + grid.n + 1) + 0.5)
        curve = R(np.minimum(ages, c.T))
        size = 1 << int(math.ceil(math.log2(len(ages) + n)))
        spectrum = np.fft.rfft(self.mass[::-1], size) * np.fft.rfft(
            curve, size
        )
        later = np.fft.irfft(spectrum, size)[n - 1 : n - 1 + grid.n + 1]
        return float(self.mass @ R(np.minimum(self.middle, c.T))) - later

    def planned(self, *times) -> List[np.ndarray]:
        """The renewals' planned replacements by each of ``times`` (arrays,
        worked out together): those with an age at start of ``T - x`` or
        more, each surviving to ``T``."""
        c = self.cycles
        x = np.concatenate(times)
        out = np.zeros(x.shape)
        if self.cells is not None and not math.isinf(c.T):
            # (One value stands for every ``x`` past ``T``.)
            s, back = np.unique(
                self.start - c.T + np.clip(x, 0.0, c.T), return_inverse=True
            )
            M = np.where(s > 0.0, c.renewals(np.maximum(s, 0.0)), 0.0)[back]
            later = c.p * np.maximum(M - self.low, 0.0)
            out = np.where(x > 0.0, later, 0.0)
        return np.split(out, np.cumsum([len(t) for t in times])[:-1])


def _cycles_window(cycles: _Cycles, start: float, window: float) -> np.ndarray:
    """``P[i, j]``: the chance of ``i`` failures and ``j`` planned
    replacements in ``[start, start + window)`` under age replacement (or
    run to failure) from the part's age now."""
    new, first = cycles.new, _First(cycles, start)
    w, p, T, unit, mesh = window, new.p, new.T, new.unit, new.mesh
    grid = _Grid(mesh.h, min(w, mesh.reach))
    kernel = grid.kernel(new.G(grid.x) / unit)
    # The planned replacements ``j`` there can be: with fewer, every total
    # and the cycle after it would have ended before the window does.
    planned = 0 if math.isinf(T) else int(math.ceil(w / T)) + 1
    j = np.arange(int(max(w - mesh.reach, 0.0) // T), planned + 1)
    later = j[j > 0]
    left = w - (later - 1) * T if planned else np.zeros(0)
    # The first event, a failure or a planned replacement, on the grid and
    # at the times the counts ask for; ``i`` failure cycles after either.
    exact = first.exact_failed(grid.x)
    failed = np.maximum(exact + first.later_failed(grid), 0.0)
    later_failed = failed - exact
    D_first, D_end, D_left, D_less = first.planned(
        grid.x, np.array([w]), left, left - T
    )
    count = new.most(w) if mesh.many else None
    A = _powers(grid, failed / unit, kernel, count)
    D = _powers(grid, D_first, kernel, count and count + 1)
    count = count or max(len(A), len(D), len(new.B))
    for sequence in (A, D):  # one more, which ``Q`` takes off the last
        sequence.append(grid.convolve(sequence[-1], kernel))

    def failed_by(y):
        exact = first.exact_failed(np.maximum(y, 0.0))
        return np.where(y > 0.0, exact + grid.at(later_failed, y), 0.0)

    def A_at(i, y):
        return failed_by(y) / unit if i == 1 else grid.at(A[i - 1], y)

    def Q(ended, next_too, by_less, y):
        # P(the cycles end before y and the next runs past it).
        out = ended - unit * next_too
        if p > 0.0:
            out = out - p * by_less
        return np.where(y > 0.0, np.maximum(out, 0.0), 0.0)

    # Those of the planned chain from now in the window, if none fails.
    chain = _planned_before(start + w, cycles.tau, T) - first.before
    counts = np.arange(count + 1)[:, None]
    orders = new.weight(counts + later - 1, counts, counts)
    P = np.zeros((count + 1, planned + 1))
    after = P[:, planned + 1 - len(later) :]  # the columns ``later``
    events = float(failed_by(np.array([w]))[0])
    events += float(D_end[0])
    events += sum(chance for _, chance in first.atoms if chain)
    if j[0] == 0:  # (past that, something is sure to happen)
        P[0, 0] = max(1.0 - events, 0.0)
    for x0, chance in first.atoms:
        if chance == 0.0:
            continue
        z = w - x0 - (later - 1) * T
        alive = np.where(later == chain, new.R(np.clip(z, 0.0, T)), 0.0)
        after[0] += chance * np.power(p, later - 1) * alive
        for i in range(1, min(count, len(new.B)) + 1):
            ended = Q(new.of(i, z), new.of(i + 1, z), new.of(i, z - T), z)
            after[i] += chance * orders[i] * ended
    for i in range(len(D) - 1) if planned else ():
        next_too = grid.at(D[i + 1], left)
        after[i] += orders[i] * Q(D_left, next_too, D_less, left)
        D_left, D_less = next_too, grid.at(D[i + 1], left - T)
    y = w - j * T if planned else np.array([w])
    for i in range(1, len(A)):
        ended = Q(A_at(i, y), A_at(i + 1, y), A_at(i, y - T), y)
        P[i, j[0] :] += new.weight(i - 1 + j, i - 1, i) * ended
    return P


# -- block replacement --------------------------------------------------------


class _Blocks(NamedTuple):
    """Block replacement's planned replacements in the windows: when each
    is, the time from it to the next, and how many come before each of
    the windows' edges."""

    times: np.ndarray
    gaps: np.ndarray
    before: np.ndarray

    @classmethod
    def of(cls, plan: _Plan, edges: np.ndarray) -> "_Blocks":
        if plan.at is not None:
            before = plan.at._before(edges)
            times = np.array(plan.at.times[: before[-1]], dtype=float)
            return cls(times, np.diff(times, append=edges[-1]), before)
        T = plan.every
        tau = T - float(plan.since or 0.0)
        before = np.array([_planned_before(edge, tau, T) for edge in edges])
        times = tau + T * np.arange(before[-1])
        return cls(times, np.full(times.size, T), before)

    def longest(self, span: float) -> float:
        """The longest the part runs in ``[0, span)`` with none."""
        first = self.times[:1] if self.times.size else [span]
        return min(float(np.max([*first, *self.gaps])), span)


def planned_times(plan: _Plan, span: float) -> np.ndarray:
    """When, before ``span`` from now, the policy can replace many parts at
    once, the one in now if it does not fail among them: the times the
    expected cost jumps at, in order."""
    if plan.policy == CALENDAR:
        found = [at for at, *_ in plan.calendar.schedule(until=span)]
        # (That leaves out what is replaced on any other day.)
        put_in = -plan.age
        while put_in < span:
            put_in, *_ = plan.calendar._next_planned(put_in, max(put_in, 0.0))
            found.append(put_in)
        return np.unique([at for at in found if at < span])
    if math.isinf(plan.every):
        return np.array([])
    # (Age replacement: as if on fixed times, while the part does not fail.)
    since = min(plan.age, plan.every) if plan.since is None else plan.since
    window = np.array([0.0, span])
    return _Blocks.of(plan._replace(since=since), window).times


def _block_window(
    life: _Life, blocks: _Blocks, edges, i: int, j: int, h, cache: dict
):
    """``P[i, j]`` from the ``i``-th of ``edges`` to the ``j``-th under
    block replacement: the planned replacements fall at fixed times, so
    their number is known, and the failures are the sum of each stretch's,
    run to failure (the first from the part in service at the start, the
    others from new)."""
    start, end = float(edges[i]), float(edges[j])
    before = int(blocks.before[i])
    these = slice(before, int(blocks.before[j]))
    inside, new = blocks.times[these], life.new()
    in_now, origin = life, 0.0
    if before:
        in_now, origin = new, float(blocks.times[before - 1])
    stretch = (float(inside[0]) if len(inside) else end) - start
    pmf = _failures(in_now, start - origin, stretch, h, cache)
    # The stretches of one length are alike: worked out once.
    lengths = np.minimum(blocks.gaps[these], end - inside)
    for length, alike in Counter(lengths.tolist()).items():
        each = _failures(new, 0.0, length, h, cache)
        pmf = np.convolve(pmf, _power(each, alike))
    P = np.zeros((len(pmf), len(inside) + 1))
    P[:, len(inside)] = pmf
    return P


def _failures(life: _Life, start, length, h, cache: dict) -> np.ndarray:
    """The chance of each number of failures in ``[start, start +
    length)`` of a part run to failure from ``life``'s age, kept in
    ``cache`` (the windows have the same stretches, and once replaced
    every part is new)."""
    if length <= 0.0:
        return np.ones(1)
    key = ("failures", life.age, start, length, h)
    if key not in cache:
        new = _new_parts(life, math.inf, _Mesh(h), start + length, cache)
        cache[key] = _cycles_window(_Cycles(life, new), start, length)[:, 0]
    return cache[key]


def _power(pmf: np.ndarray, k: int) -> np.ndarray:
    """The distribution of the sum of ``k`` independent counts of
    distribution ``pmf``."""
    return repeated(pmf, k, lambda a, b: _trim(np.convolve(a, b)), np.ones(1))


def repeated(one, k: int, together, none):
    """``k`` of ``one`` together, by repeated squaring: ``together`` puts
    two together, and ``none`` is none of them."""
    out = none
    while k:
        if k & 1:
            out = together(out, one)
        k >>= 1
        if k:
            one = together(one, one)
    return out


def _trim(pmf: np.ndarray) -> np.ndarray:
    keep = np.flatnonzero(pmf >= 1e-20)
    return pmf[: keep[-1] + 1] if len(keep) else pmf[:1]


# -- simulated ---------------------------------------------------------------


def _sampler(part):
    quantile = stream_sampler(part.reliability)
    if quantile is None:
        raise NotImplementedError(
            "The part's life cannot be drawn by its quantile function: "
            "use the default, method='exact'."
        )
    return quantile


def _on_edges(when: np.ndarray, edges: np.ndarray, near: float) -> np.ndarray:
    """Planned replacements' times, one less than ``near`` before a
    window's edge put at it (they differ by rounding, and it falls in the
    window after)."""
    after = np.searchsorted(edges, when, "right")
    edge = edges[np.minimum(after, len(edges) - 1)]
    return np.where((edge > when) & (edge - when <= near), edge, when)


def _simulate(
    part,
    plan: _Plan,
    edges: np.ndarray,
    mc_samples: int,
    seed,
    factor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
):
    """The failures and planned replacements of ``mc_samples`` seeded
    histories of the part in each window between ``edges`` (from 0):
    two arrays of shape ``(windows, mc_samples)``; for a calendar policy,
    the planned replacements by kind too, ``{kind: (price, array)}``.

    With ``factor`` (the discount factor at each of an array of times),
    each history's cost in each window as a present value too, last: each
    failure's ``cu`` and each planned replacement's price times the
    factor at its time. Nothing else here needs the part's prices."""
    rng = np.random.default_rng(seed)
    cu = getattr(part, "cu", 0.0)
    quantile, model = _sampler(part), part.reliability
    if plan.policy != SERVICED:  # (told by its hazard, at any age)
        _Life(part, plan.age)  # refuses an age that next to none gets to
    dead = dead_share(model)
    horizon = float(edges[-1])
    windows = len(edges) - 1
    failures = np.zeros((windows, mc_samples), dtype=int)
    planned = np.zeros((windows, mc_samples), dtype=int)
    worth = np.zeros((windows, mc_samples))
    cp = plan.price or 0.0

    def draw(n: int, aged: bool) -> np.ndarray:
        if n == 0:  # (a regression's quantiles take one share or more)
            return np.empty(0)
        u = rng.random(n)
        age = plan.age if aged else 0.0
        if age > 0.0 or dead:  # those that work at it
            return lives_left(model, age, 1.0 - u)
        return np.asarray(quantile(u), dtype=float)

    def put_in(counts, who, when, rows=None, at=None):
        # The parts dead on arrival before each that works, put in then.
        if not dead:
            return
        many = rng.geometric(1.0 - dead, len(who)) - 1
        each = [
            None if one is None else np.repeat(one, many) for one in (rows, at)
        ]
        tally(counts, np.repeat(who, many), np.repeat(when, many), cu, *each)

    def tally(counts, who, when, price: float, rows=None, at=None):
        # ``rows``, the windows they are in, where their times do not say
        # it, and ``at``, which of the plan's given times they are at.
        if rows is None:
            rows = np.searchsorted(edges, when, "right") - 1
        np.add.at(counts, (rows, who), 1)
        if factor is not None:
            each = factor(when) if at is None else at_times[at]
            np.add.at(worth, (rows, who), price * each)

    def found(*out):
        return out + (worth,) if factor is not None else out

    if plan.policy == CALENDAR:
        return found(
            *_simulate_calendar(plan, edges, draw, tally, mc_samples, cu)
        )
    if factor is not None and plan.at is not None:
        at_times = plan.at._factors(factor)
    if plan.policy == ON_CONDITION:
        from repyability.maintenance._inspection_counts import (
            simulated_inspected,
        )

        return found(
            *simulated_inspected(
                plan, edges, draw, tally, put_in, mc_samples, cu, cp, rng
            )
        )
    if plan.policy == SERVICED:
        from repyability.maintenance._serviced_counts import (
            simulated_serviced,
        )

        failures = simulated_serviced(
            part, plan, edges, tally, put_in, mc_samples, cu, rng
        )
        return found(failures, planned)
    T = plan.every
    if plan.policy == BLOCK:
        blocks = _Blocks.of(plan, edges)
        rows = in_windows(blocks.before)
        np.add.at(planned, rows, 1)
        if factor is not None:
            each = at_times if plan.at is not None else factor(blocks.times)
            np.add.at(worth, rows, cp * np.asarray(each)[:, None])
        starts = [0.0, *blocks.times]
        everyone = np.arange(mc_samples)
        at_start = np.zeros(mc_samples, dtype=int)
        if plan.age == 0.0:
            put_in(failures, everyone, np.zeros(mc_samples), at_start)
        for k, (start, end) in enumerate(zip(starts, [*starts[1:], horizon])):
            if k:
                put_in(
                    failures,
                    everyone,
                    np.full(mc_samples, start),
                    np.full(mc_samples, rows[k - 1]),
                    None if plan.at is None else np.full(mc_samples, k - 1),
                )
            t = start + draw(mc_samples, k == 0)
            active = np.flatnonzero(t < end)
            while len(active):
                tally(failures, active, t[active], cu)
                put_in(failures, active, t[active])
                t[active] += draw(len(active), False)
                active = active[t[active] < end]
        return found(failures, planned)
    # Run to failure and age replacement: cycle by cycle.
    t = np.zeros(mc_samples)
    age = np.full(mc_samples, plan.age)
    life_left = draw(mc_samples, True)
    active = np.arange(mc_samples)
    if plan.age == 0.0:
        put_in(failures, active, t, np.zeros(mc_samples, dtype=int))
    while len(active):
        until = np.maximum(T - age[active], 0.0)
        failed = life_left[active] < until
        ends = t[active] + np.where(failed, life_left[active], until)
        ends[~failed] = _on_edges(ends[~failed], edges, _ROUND * T)
        inside = ends < horizon
        active, failed, ends = active[inside], failed[inside], ends[inside]
        tally(failures, active[failed], ends[failed], cu)
        tally(planned, active[~failed], ends[~failed], cp)
        put_in(failures, active, ends)
        t[active] = ends
        age[active] = 0.0
        life_left[active] = draw(len(active), False)
    return found(failures, planned)


def _simulate_calendar(
    plan: _Plan, edges, draw, tally, mc_samples: int, cu: float
):
    """``_simulate`` under a calendar policy: each cycle ends in a failure
    or at the planned replacement the policy fixes for a unit put in when
    the cycle starts (the part in now: put in ``age`` before 0)."""
    policy = plan.calendar
    horizon = float(edges[-1])
    windows = len(edges) - 1
    failures = np.zeros((windows, mc_samples), dtype=int)
    by_kind: dict = {}
    t = np.zeros(mc_samples)
    put_in = np.full(mc_samples, -plan.age)
    life_left = draw(mc_samples, True)
    active = np.arange(mc_samples)
    while len(active):
        due = [
            policy._next_planned(put_in[r], max(put_in[r], 0.0))
            for r in active
        ]
        until = np.array([d[0] for d in due]) - t[active]
        failed = life_left[active] < until
        ends = t[active] + np.where(failed, life_left[active], until)
        ends[~failed] = _on_edges(ends[~failed], edges, 1e-12 * horizon)
        inside = ends < horizon
        tally(
            failures,
            active[failed & inside],
            ends[failed & inside],
            cu,
        )
        for k in np.flatnonzero(~failed & inside):
            _, price, kind = due[k]
            if kind not in by_kind:
                by_kind[kind] = (
                    float(price),
                    np.zeros((windows, mc_samples), dtype=int),
                )
            tally(by_kind[kind][1], active[k : k + 1], ends[k : k + 1], price)
        active, ends = active[inside], ends[inside]
        t[active] = ends
        put_in[active] = ends
        life_left[active] = draw(len(active), False)
    planned = sum(
        (counts for _, counts in by_kind.values()),
        np.zeros((windows, mc_samples), dtype=int),
    )
    return failures, planned, by_kind


# -- the answer ---------------------------------------------------------------


def _percentile(costs, probabilities, q: float) -> float:
    cumulative = np.cumsum(probabilities)
    index = int(np.searchsorted(cumulative, q / 100.0 - 1e-12))
    return float(costs[min(index, len(costs) - 1)])


def _above(costs, probabilities, budget: float) -> float:
    return float(np.sum(probabilities[costs > budget]))


def _by_cost(P: np.ndarray, cu: float, cp: float):
    """The distinct costs of the outcomes, cheapest first, and the chance
    of each."""
    i, j = np.indices(P.shape)
    return _merged((cu * i + cp * j).ravel(), P.ravel())


def _merged(cost: np.ndarray, mass: np.ndarray):
    """The distinct values of ``cost``, cheapest first, and the total
    ``mass`` of each."""
    order = np.argsort(cost, kind="stable")
    cost, mass = cost[order], mass[order]
    scale = max(float(np.max(np.abs(cost))), 1.0)
    new = np.concatenate([[True], np.diff(cost) > 1e-12 * scale])
    groups = np.cumsum(new) - 1
    costs = cost[new]
    probabilities = np.bincount(groups, weights=mass)
    keep = probabilities > 0.0
    keep[0] = True
    return costs[keep], probabilities[keep]


class _ByKind(NamedTuple):
    """A calendar policy's counts by kind: the kinds and their prices, and
    for each vector of planned replacements by kind, the chance of each
    number of failures."""

    names: Tuple[str, ...]
    prices: Tuple[float, ...]
    by_vector: Dict[Tuple[int, ...], np.ndarray]

    def costs(self, cu: float):
        cost, mass = [], []
        for vector, column in self.by_vector.items():
            planned = float(np.dot(vector, self.prices))
            cost.append(cu * np.arange(len(column)) + planned)
            mass.append(column)
        return _merged(np.concatenate(cost), np.concatenate(mass))

    def outcomes(self, cu: float) -> list:
        out = []
        for vector, column in self.by_vector.items():
            planned = dict(zip(self.names, (int(v) for v in vector)))
            spent = float(np.dot(vector, self.prices))
            for i in np.flatnonzero(column >= 1e-12):
                out.append(
                    {
                        "failures": int(i),
                        "planned": planned,
                        "cost": cu * int(i) + spent,
                        "probability": float(column[i]),
                    }
                )
        return sorted(out, key=lambda o: -o["probability"])


class _Counted(NamedTuple):
    """A window's counts, worked out: ``P[i, j]`` the chance of ``i``
    failures and ``j`` planned replacements, the same on a grid twice as
    coarse, any chance dropped on the way and, for a calendar policy, the
    counts by kind."""

    P: np.ndarray
    coarse: np.ndarray
    dropped: float = 0.0
    by_kind: Optional[_ByKind] = None

    def on_both_grids(self) -> np.ndarray:
        """``P`` and ``coarse``, stacked, each as large as the larger."""
        tables = (self.P, self.coarse)
        rows, columns = np.max([P.shape for P in tables], axis=0)
        out = np.zeros((2, rows, columns))
        for into, P in zip(out, tables):
            into[: P.shape[0], : P.shape[1]] = P
        return out

    def expected_by_kind(self) -> Dict[str, float]:
        """The expected number of planned replacements of each kind, under
        a calendar policy."""
        out: Dict[str, float] = {}
        if self.by_kind is not None:
            for vector, column in self.by_kind.by_vector.items():
                for kind, number in zip(self.by_kind.names, vector):
                    mean = int(number) * float(column.sum())
                    out[kind] = out.get(kind, 0.0) + mean
        return out

    @property
    def precision(self) -> float:
        """The largest change of a probability from the coarser grid, plus
        the chance left out."""
        fine, coarse = self.on_both_grids()
        missing = max(0.0, 1.0 - float(self.P.sum())) + self.dropped
        return float(np.abs(fine - coarse).max()) + missing


def _all_failed(
    counts: _Counted, new: bool, dead: float, in_place: bool
) -> _Counted:
    """``counts`` of the parts that worked as they were put in, with those
    dead on arrival: ``new`` where one is put in as the window starts, and
    ``in_place`` where that is the only one, repaired where it is."""
    if not dead:
        return counts

    def both(P: np.ndarray) -> np.ndarray:
        if in_place:
            return or_one_more(P, dead) if new else P
        return with_dead(P, np.arange(P.shape[1]), int(new), dead)

    # (A calendar policy, whose counts are by kind too, is of no such part.)
    return counts._replace(P=both(counts.P), coarse=both(counts.coarse))


class _Counter:
    """The counts of a part on ``plan`` in windows of ``[0, span)``, each
    worked out by a call on the grid ``mesh`` (``cache`` keeps what the
    calls share, a fleet's too)."""

    def __init__(self, part, plan: _Plan, edges: np.ndarray, cache: dict):
        self.plan, self.edges, self.cache = plan, edges, cache
        self.life = _Life(part, plan.age)
        span = float(edges[-1])
        if plan.policy == CALENDAR:
            from repyability.maintenance._window_calendar import grid_step

            self.mesh = _Mesh(grid_step(plan.calendar) / 2.0)
        elif plan.policy == BLOCK:
            self.blocks = _Blocks.of(plan, edges)
            span = self.blocks.longest(span)
            self.mesh = _mesh(self.life, part, math.inf, span, cache)
        else:
            self.mesh = _mesh(self.life, part, plan.every, span, cache)
        self.cycles: Dict[float, _Cycles] = {}

    def __call__(self, i: int, j: int) -> _Counted:
        """The counts from the ``i``-th edge to the ``j``-th."""
        if self.plan.policy == CALENDAR:
            return self._by_calendar(
                float(self.edges[i]), float(self.edges[j])
            )
        h = self.mesh.h
        return _Counted(self._on(h, i, j), self._on(2 * h, i, j))

    def _on(self, h: float, i: int, j: int) -> np.ndarray:
        """The counts in the window on a grid of step ``h``."""
        cache, edges = self.cache, self.edges
        if self.plan.policy == BLOCK:
            return _block_window(self.life, self.blocks, edges, i, j, h, cache)
        start, end = float(edges[i]), float(edges[j])
        # With many intervals in the span, every window's cycles are on
        # the one grid, and are worked out once.
        mesh = self.mesh._replace(h=h)
        horizon = mesh.reach if mesh.many else start + (end - start)
        cycles = self.cycles.get(h)
        if cycles is None or cycles.new.horizon != horizon:
            new = _new_parts(self.life, self.plan.every, mesh, horizon, cache)
            cycles = self.cycles[h] = _Cycles(self.life, new)
        return _cycles_window(cycles, start, end - start)

    def _by_calendar(self, start: float, end: float) -> _Counted:
        """Under a calendar policy: on grids of half the policy's step and
        of its step (``_window_calendar``)."""
        from repyability.maintenance._window_calendar import window_counts

        (fine, by_vector, dropped), (coarse, _, _) = (
            window_counts(
                self.life, self.plan.calendar, start, end, h, self.cache
            )
            for h in (self.mesh.h, 2 * self.mesh.h)
        )
        kinds = self.cache["kinds"]
        by_kind = _ByKind(
            tuple(kinds.names),
            tuple(kinds.prices),
            {kinds.full(v): c for v, c in by_vector.items()},
        )
        return _Counted(fine, coarse, dropped, by_kind)


def windows(edges, whole: bool) -> list:
    """The windows between ``edges``, each its start and end; with
    ``whole``, all of them as one, last."""
    out = list(zip(edges[:-1], edges[1:]))
    return out + [(edges[0], edges[-1])] if whole else out


def counted(
    part, plans: List[_Plan], edges: np.ndarray, whole: bool
) -> Iterator[List[_Counted]]:
    """The counts in each of the ``windows``: for each, those of a part on
    each of ``plans`` (one policy, from different states), those dead on
    arrival included."""
    dead = dead_share(part.reliability)
    new = [plan.age == 0.0 for plan in plans]
    in_place = getattr(plans[0].at, "in_place", False)
    for (i, _), each in zip(
        windows(range(len(edges)), whole), _counted(part, plans, edges, whole)
    ):
        yield [
            _all_failed(c, one and i == 0, dead, in_place)
            for c, one in zip(each, new)
        ]


def _counted(
    part, plans: List[_Plan], edges: np.ndarray, whole: bool
) -> Iterator[List[_Counted]]:
    """``counted``, of the parts that work as they are put in. All are on
    one grid, the finest any of them needs, so that they share the cycles of
    new parts."""
    if plans[0].policy == ON_CONDITION:
        from repyability.maintenance._inspection_counts import (
            counted_inspected,
        )

        yield from counted_inspected(part, plans, edges, whole)
        return
    if plans[0].policy == SERVICED:
        from repyability.maintenance._serviced_counts import counted_serviced

        yield from counted_serviced(part, plans, edges, whole)
        return
    cache: dict = {}
    counters = [_Counter(part, plan, edges, cache) for plan in plans]
    mesh = min((c.mesh for c in counters), key=lambda m: m.h)
    for counter in counters:
        counter.mesh = mesh
    nothing = _Counted(np.ones((1, 1)), np.ones((1, 1)))
    for i, j in windows(range(len(edges)), whole):
        # (Nothing passes in a window of no length, but for what a plan's
        # own times say is in it.)
        still = edges[i] == edges[j] and plans[0].at is None
        yield [nothing if still else counter(i, j) for counter in counters]


def histories(part, plan: _Plan, edges, n: int, seed, whole: bool):
    """``_simulate``'s failures, planned replacements and, for a calendar
    policy, planned replacements by kind (None otherwise) in each window;
    with ``whole``, the whole span's last."""
    found = _simulate(part, plan, edges, n, seed)
    failures, planned = found[0], found[1]
    by_kind = found[2] if plan.policy == CALENDAR else None
    if whole:
        failures = np.vstack([failures, failures.sum(axis=0)])
        planned = np.vstack([planned, planned.sum(axis=0)])
        if by_kind is not None:
            by_kind = {
                kind: (price, np.vstack([c, c.sum(axis=0)]))
                for kind, (price, c) in by_kind.items()
            }
    return failures, planned, by_kind


def shares(f: np.ndarray, j: np.ndarray, first=(0, 0)) -> np.ndarray:
    """The share of the simulations with each count: ``f`` failures and
    ``j`` planned replacements in each, counted from ``first``."""
    f, j = f - first[0], j - first[1]
    P = np.zeros((f.max() + 1, j.max() + 1))
    np.add.at(P, (f, j), 1.0 / len(f))
    return P


def replacement_chances(P: np.ndarray) -> np.ndarray:
    """The chance of each number of replacements, failures and planned
    ones together, from ``P[i, j]``, that of ``i`` and ``j`` of them."""
    in_all = np.add.outer(np.arange(P.shape[0]), np.arange(P.shape[1]))
    return np.bincount(in_all.ravel(), weights=P.ravel())


def _simulated(part, plan: _Plan, edges, n: int, seed, whole: bool) -> list:
    """Each window's share of the simulations with each count, each
    simulation's cost in it and, for a calendar policy, the shares by
    kind; with ``whole``, the whole span's last, from the same
    histories."""
    failures, planned, by_kind = histories(part, plan, edges, n, seed, whole)
    cu, cp = float(part.cu), plan.price or 0.0
    out: List[Tuple[np.ndarray, np.ndarray, Optional[_ByKind]]] = []
    for w, (f, j) in enumerate(zip(failures, planned)):
        P = shares(f, j)
        if by_kind is None:
            out.append((P, cu * f + cp * j, None))
            continue
        names = tuple(by_kind)
        prices = tuple(by_kind[k][0] for k in names)
        counts = np.array([by_kind[k][1][w] for k in names]).reshape(
            len(names), n
        )
        spent = np.asarray(prices) @ counts if names else np.zeros(n)
        vectors: Dict[Tuple[int, ...], np.ndarray] = {}
        for r in range(n):
            vector = tuple(int(c) for c in counts[:, r])
            if vector not in vectors:
                vectors[vector] = np.zeros(f.max() + 1)
            vectors[vector][f[r]] += 1.0 / n
        out.append((P, cu * f + spent, _ByKind(names, prices, vectors)))
    return out


def _route(method, mc_samples, seed):
    """The method, and the number of simulations (None for the numerical
    route), checked."""
    checks.one_of("method", method, ("exact", "simulate"))
    seed = checks.seed(seed)
    if method == "exact":
        if mc_samples is not None or seed is not None:
            raise ValueError(
                "mc_samples and seed are for method='simulate'; the "
                "default, method='exact', draws nothing."
            )
        return None, None
    n = _SIMULATIONS if mc_samples is None else mc_samples
    if not (
        isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 1
    ):
        raise ValueError(
            f"mc_samples must be a whole number, more than 1; got {n!r}."
        )
    return int(n), seed


def _distribution(
    part, plan: _Plan, start, end, found, levels, budget, simulated
) -> CostDistribution:
    """A window's counts, priced: its ``CostDistribution`` from ``found``,
    ``(P, precision or each simulation's cost, by kind)``."""
    P, extra, by_kind = found
    precision, costs_each = (None, extra) if simulated else (extra, None)
    cu, cp = float(part.cu), plan.price or 0.0
    if by_kind is None:
        costs, cost_probabilities = _by_cost(P, cu, cp)
    else:
        costs, cost_probabilities = by_kind.costs(cu)
    i = np.arange(P.shape[0])
    j = np.arange(P.shape[1])
    by_failures = P.sum(axis=1)
    by_planned = P.sum(axis=0)
    total = float(P.sum())
    mean = float(costs @ cost_probabilities) / total
    variance = float((costs - mean) ** 2 @ cost_probabilities) / total
    standard_error, n = None, None
    if costs_each is not None:
        n = len(costs_each)
        standard_error = float(np.std(costs_each, ddof=1) / math.sqrt(n))
    return CostDistribution(
        float(start),
        float(end - start),
        plan.policy,
        plan.every if math.isfinite(plan.every) else None,
        plan.age,
        plan.since,
        cu,
        plan.price,
        "simulated" if simulated else "numerical",
        P,
        by_failures,
        by_planned,
        costs,
        cost_probabilities,
        mean,
        math.sqrt(max(variance, 0.0)),
        float(i @ by_failures),
        float(j @ by_planned),
        levels,
        np.array([_percentile(costs, cost_probabilities, q) for q in levels]),
        budget,
        None if budget is None else _above(costs, cost_probabilities, budget),
        precision,
        standard_error,
        n,
        None if by_kind is None else by_kind.names,
        None if by_kind is None else by_kind.prices,
        None if by_kind is None else by_kind.outcomes(cu),
    )


def distributions(
    part,
    edges,
    every,
    resets,
    age,
    since_renewal,
    budget,
    levels,
    method,
    mc_samples,
    seed,
    whole: bool = False,
    calendar=None,
    at=None,
) -> list:
    """A ``CostDistribution`` for each window between ``edges`` (from 0),
    the inputs checked (the work of ``cost_distribution`` and
    ``cost_by_window``); with ``whole``, the whole span's last."""
    _check_part(part)
    plan = _plan(part, every, resets, age, since_renewal, calendar, at=at)
    levels = tuple(_level(q) for q in np.atleast_1d(levels))
    if budget is not None:
        budget = _budget(budget)
    n, seed = _route(method, mc_samples, seed)
    edges = np.asarray(edges, dtype=float)
    if n is None:
        found = [
            (c.P, c.precision, c.by_kind)
            for (c,) in counted(part, [plan], edges, whole)
        ]
    else:
        found = _simulated(part, plan, edges, n, seed, whole)
    return [
        _distribution(part, plan, a, b, f, levels, budget, n is not None)
        for (a, b), f in zip(windows(edges, whole), found)
    ]


def cost_distribution(
    part,
    window,
    every=None,
    *,
    resets=None,
    age=0.0,
    since_renewal=None,
    calendar=None,
    at=None,
    budget=None,
    levels=LEVELS,
    method: str = "exact",
    mc_samples: Optional[int] = None,
    seed=None,
) -> CostDistribution:
    """The work of ``NonRepairable.cost_distribution`` (see there)."""
    window = _number(window, "window", strict=True)
    return distributions(
        part,
        [0.0, window],
        every,
        resets,
        age,
        since_renewal,
        budget,
        levels,
        method,
        mc_samples,
        seed,
        calendar=calendar,
        at=at,
    )[0]
