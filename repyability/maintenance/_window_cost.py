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

**The counts.** Run to failure, and replaced at an age, the part's history
is a run of cycles, each ending in a failure or a planned replacement:
``_window_cycles`` works out the chance of each number of each. Under block
replacement every ``T``, the planned replacements fall at fixed times, so
``N_p`` is known, and the part runs to failure between them, from new after
each: ``N_f`` is the sum of independent counts, one for each stretch between
planned replacements (the first from the part's age), each from run to
failure, and its distribution their convolution. The times need not be even
(``ReplacementsAt``: a service's dates on the part's clock).

**The grid.** Its first step is sized from the lives (``_STEPS_PER_SPREAD``
steps per interquartile range of the life new and of the part's life left, at
least ``_MIN_STEPS`` over the span; never in absolute time), and has some
chances to follow that turn on a short time: of a year, a part replaced 364
days old leaves a day and a quarter, in which all the failures come of those
that have one planned replacement in it too. The first step goes a few times
into the shortest such time (``_IN_SHORTEST``, ``Cycles.shortest``), and is
then halved. With as many planned replacements as the window has room for,
though, its failures all come in what those leave of it, which may be a
moment: from now on, these chances are worked out on a grid over that time
alone (``_most_planned``). The error of a chance falls as the square of the
step: each chance is taken from two grids by Richardson's step, until two such
differ by no more than ``CLOSE`` of it (``in_the_limit``). Where the
finest grid there is (``_MAX_STEPS``) leaves some chance unsure, the call says
so (``TOLD``).
``precision`` is the largest difference of a chance between the last two,
plus what the chances lack of 1 or have too much.

**A calendar policy** (a ``CalendarPolicy``: at each opportunity, replace
the part if it is at least that time's threshold age) prices its planned
replacements by kind of opportunity and starts each cycle at a time of
its own: ``_window_calendar`` works it out, from the policy's own step on.
One that replaces nothing by the last window's end runs the part to failure.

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
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import partial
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

from repyability.maintenance._at_times import AtTimes, in_windows
from repyability.maintenance._dead_on_arrival import (
    dead_share,
    or_one_more,
    with_dead,
    working,
)
from repyability.maintenance._decisions import _survival_at
from repyability.maintenance._options import require_life
from repyability.maintenance._window_cycles import Cut, Cycles, orders
from repyability.rbd._model_utils import reached, require_told
from repyability.rbd._sampling import lives_left, stream_sampler
from repyability.rbd.results import _ResultMapping
from repyability.rbd.routes import Refused
from repyability.utils import checks
from repyability.utils.vectors import ROUNDED
from repyability.utils.wrappers import outside_level

#: Grid steps per interquartile range of a life, at least over the span and
#: in the shortest time that a chance turns on; and the most, on the first grid
#: and on the last.
_STEPS_PER_SPREAD = 100
_MIN_STEPS = 500
_IN_SHORTEST = 4
#: The first grid's steps at least over what the most planned replacements that
#: there is room for leave of a window.
_STEPS_LEFT = 2**10
_FIRST_STEPS, _MAX_STEPS = 2**14, 2**18
#: The grid is halved until the last step changes a chance by no more than
#: this share of itself, or of ``SMALL``.
CLOSE = 1e-4
SMALL = 1e-11
#: A chance the last step changes by more than this share of itself, or of
#: ``LEAST``, on the finest grid there is, is unsure: the call warns.
TOLD = 1e-3
LEAST = 1e-12
#: Chances that together are below this are left out.
_TAIL = 1e-13
#: The most of the policy's intervals the grid is as long as.
_INTERVALS = 30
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
    # At which of the windows' edges the part's clock has stood since before
    # the window's end: what falls at one is in the window that ends there,
    # where at any other (None: at every edge) it is in the one that starts.
    stood: Optional[np.ndarray] = None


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
        self.part = part
        self.sf = partial(_survival_at, working(part.reliability))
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


def _step(life: _Life, part, length: float, cache: dict) -> float:
    """The step to start from, for a grid of ``length``: so many to the
    interquartile range of the life new and of the part's life left, and at
    least so many over the whole. (``cache`` keeps the new life's range.)"""
    from repyability.rbd._model_utils import failure_time_scale

    scale = failure_time_scale(part.reliability)
    if not (math.isfinite(scale) and scale > 0.0):
        scale = length
    if "spread" not in cache:
        cache["spread"] = _spread(life.R, scale)
    spreads = [cache["spread"], _spread(life.S, scale)]
    step = min(s for s in [*spreads, length] if s is not None)
    step = min(step / _STEPS_PER_SPREAD, length / _MIN_STEPS)
    return max(step, length / _FIRST_STEPS)


# -- when a plan's replacements fall due --------------------------------------


class Due(NamedTuple):
    """A plan's replacements of parts that do not fail, which are known
    beforehand (block replacement's, whatever fails), in the windows between
    ``edges``: the ``times`` they fall due at, the time from each to the next
    (``gaps``), and how many come ``before`` each edge. One at an edge where
    the clock has ``stood`` is done, and before it; at any other it is after.
    An edge that only rounding tells from one of the times is at it, so that
    a part put in then has run nothing by it."""

    edges: np.ndarray
    stood: np.ndarray
    before: np.ndarray
    times: np.ndarray
    gaps: np.ndarray

    @classmethod
    def of(cls, plan: _Plan, edges) -> "Due":
        edges = np.asarray(edges, dtype=float)
        stood = np.zeros(edges.size, dtype=bool)
        if plan.stood is not None:
            stood = np.asarray(plan.stood, dtype=bool)
        T = plan.every
        if plan.at is not None:
            before = plan.at._before(edges)
            times = np.array(plan.at.times[: before[-1]], dtype=float)
            gaps = np.diff(times, append=edges[-1])
            return cls(edges, stood, before, times, gaps)
        if math.isinf(T):
            before = np.zeros(edges.size, dtype=int)
            return cls(edges, stood, before, np.empty(0), np.empty(0))
        # (Age replacement: a part past the age is due now.)
        since = min(plan.age, T) if plan.since is None else plan.since
        first = T - since
        k = np.rint((edges - first) / T)
        own = first + T * k
        at = (k >= 0.0) & (np.abs(edges - own) <= ROUNDED * (edges + T))
        before = np.where(at, k + stood, np.ceil((edges - first) / T))
        before = np.maximum(before, 0.0).astype(int)
        times = first + T * np.arange(before[-1])
        gaps = np.full(times.size, T)
        return cls(np.where(at, own, edges), stood, before, times, gaps)

    @property
    def runs(self) -> np.ndarray:
        """How long the part in now runs to the first of the times (or to the
        last edge, with none), and each one put in at them to the next."""
        first = self.times[:1] if self.times.size else self.edges[-1:]
        return np.append(first, self.gaps)

    def cut(self, age: float, i: int, j: int, beside: float = 0.0) -> Cut:
        """The window from the ``i``-th of the edges to the ``j``-th, of a
        part ``age`` old now: each edge but the first, which is now, taken so
        far ``beside`` it, past what is done at it or short of what is not."""
        aside = np.where(self.stood, beside, -beside)
        aside[0] = 0.0
        start, end = (float(self.edges[e] + aside[e]) for e in (i, j))
        these = slice(int(self.before[i]), int(self.before[j]))
        inside = self.times[these]
        lengths = np.minimum(self.gaps[these], end - inside)
        put_in = 0.0
        if self.before[i]:
            age, put_in = 0.0, float(self.times[self.before[i] - 1])
        out = float(inside[0]) if len(inside) else end
        return Cut(age, start - put_in, out - put_in, lengths)


def planned_times(plan: _Plan, span: float, stood: bool = False) -> np.ndarray:
    """When, before ``span`` from now (or at it, if the clock has ``stood``
    there), the policy can replace many parts at once, the one in now if it
    does not fail among them: the times the expected cost jumps at, in
    order."""
    if plan.policy == CALENDAR:
        within = np.nextafter(span, math.inf) if stood else span
        found = [at for at, *_ in plan.calendar.schedule(until=within)]
        # (That leaves out what is replaced on any other day.)
        put_in = -plan.age
        while put_in < within:
            put_in, *_ = plan.calendar._next_planned(put_in, max(put_in, 0.0))
            found.append(put_in)
        return np.unique([at for at in found if at < within])
    plan = plan._replace(stood=np.array([False, stood]))
    return Due.of(plan, [0.0, span]).times


# -- block replacement --------------------------------------------------------


def _stretches(cut: Cut, beside: float = 0.0) -> List[Cut]:
    """A window under block replacement as what each part has of it, run to
    failure: all but the last to so far ``beside`` its replacement, as at one
    instant a failure comes first."""
    first = cut._replace(lengths=np.empty(0))
    ends = np.append(first.end, cut.lengths)
    ends[:-1] += beside
    first = first._replace(end=float(ends[0]))
    return [first, *(Cut(0.0, 0.0, end) for end in ends[1:].tolist())]


def _block_window(cycles: Cycles, stretches: List[Cut], h: float):
    """``P[i, j]`` in a window under block replacement, on the grid of step
    ``h``: the planned replacements fall at fixed times, so their number is
    known, and the failures are the sum of each stretch's."""
    first, *others = stretches
    pmf = _failures(cycles, first, h)
    # The stretches of one length are alike: worked out once.
    for length, alike in Counter(each.end for each in others).items():
        each = _failures(cycles, Cut(0.0, 0.0, length), h)
        pmf = np.convolve(pmf, _power(each, alike))
    P = np.zeros((len(pmf), len(others) + 1))
    P[:, len(others)] = pmf
    return P


def _most_planned(run: Cycles, new: Cycles, cut: Cut, h: float) -> np.ndarray:
    """In a window from now, under age replacement: the chance of each number
    of failures with as many planned replacements as there is room for. The
    parts that fail then have together what those replacements leave of the
    window, less the age of the part in now if it is one of them, as if they
    were ``run`` to failure: whichever of the replacements they come between,
    on a grid of step ``h`` over that time alone."""
    left, planned = float(cut.lengths[-1]), len(cut.lengths)
    life = new.new(new.every)  # (On one cell: its chances are the life's.)
    # The part in now is replaced: ``planned - 1`` more to place.
    lasts = float(life.lasts(max(cut.age, new.every)))
    lasts /= float(life.aged.lasts(cut.age))

    def ways(i):
        return lasts * orders(i + planned - 1, i, life.p, 0.0)

    fails = run.counts(Cut(0.0, 0.0, left), h, ways=ways)[:, 0]
    out = ways(np.arange(len(fails))) * fails
    if left > cut.age:
        # It fails: they are all after it.
        def after(i):
            i = np.maximum(i, 1)
            return orders(i - 1 + planned, i - 1, life.p, 0.0)

        own = Cut(cut.age, 0.0, left - cut.age)
        fails = run.counts(own, h, ways=after)[:, 0]
        fails[0] = 0.0
        first = after(np.arange(len(fails))) * fails
        out, first = _padded(out[:, None], first[:, None])
        out = (out + first)[:, 0]
    return out


def _failures(cycles: Cycles, stretch: Cut, h: float) -> np.ndarray:
    """The chance of each number of failures in a ``stretch`` of a part run
    to failure."""
    age, start, end, _ = stretch
    if end <= start:
        return np.ones(1)
    so_far = Cut(age, 0.0, start) if start > 0.0 else None
    return cycles.counts(stretch, h, so_far)[:, 0]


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


class _Within:
    """Which of the windows between ``edges`` what happens at a time is in,
    under a plan. (A time and an edge that only rounding tells apart, of the
    plan's interval too, are one.)"""

    def __init__(self, plan: _Plan, edges: np.ndarray):
        every = plan.every if math.isfinite(plan.every) else 0.0
        self.near = ROUNDED * (float(edges[-1]) + every)
        self.starts = self.ends = edges - self.near
        if plan.stood is not None:
            after = np.nextafter(edges + self.near, math.inf)
            self.ends = np.where(plan.stood, after, self.starts)

    def __call__(self, when, since=None) -> np.ndarray:
        """That of each of ``when``, or of the failure then of a part put in
        at ``since``: however soon it fails, it has to run first, which one
        put in as the clock stands does in the next window."""
        rows = np.searchsorted(self.ends, when, "right") - 1
        if since is None:
            return rows
        runs = np.searchsorted(self.starts, since, "right") - 1
        return np.maximum(rows, runs)


def _fails_first(lasts, gap, near, after=0.0) -> np.ndarray:
    """Whether parts that would each last for ``lasts`` fail before a planned
    replacement at the end of a ``gap``, put in so long ``after`` its start.
    One that would do both at an instant (``near``, by rounding) fails, and
    then what is due is done; but not one put in at that instant, which has
    run nothing."""
    with np.errstate(invalid="ignore"):  # (never the one, nor the other)
        late = lasts - gap + after
    return (late <= near) & (gap - after > near)


def _simulate(
    part,
    plan: _Plan,
    edges: np.ndarray,
    mc_samples: int,
    seed,
    factor: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
):
    """The failures and planned replacements of ``mc_samples`` seeded
    histories of the part in each window between ``edges`` (from 0):
    two arrays of shape ``(windows, mc_samples)``; for a calendar policy,
    the planned replacements by kind too, ``{kind: (price, array)}``.

    With ``factor`` (the discount factor at each of an array of times, in
    each of an array of the windows), each history's cost in each window as a
    present value too, last: each failure's ``cu`` and each planned
    replacement's price times the factor at its time. Nothing else here needs
    the part's prices."""
    rng = np.random.default_rng(seed)
    cu = getattr(part, "cu", 0.0)
    quantile, model = _sampler(part), part.reliability
    if plan.policy != SERVICED:  # (told by its hazard, at any age)
        _Life(part, plan.age)  # refuses an age that next to none gets to
    dead = dead_share(model)
    T, within = plan.every, _Within(plan, edges)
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
            rows = within(when)
        np.add.at(counts, (rows, who), 1)
        if factor is not None:
            each = factor(when, rows) if at is None else at_times[at]
            np.add.at(worth, (rows, who), price * each)

    def found(*out):
        return out + (worth,) if factor is not None else out

    if plan.policy == CALENDAR:
        return found(
            *_simulate_calendar(
                plan, within, windows, draw, tally, put_in, mc_samples, cu
            )
        )
    if factor is not None and plan.at is not None:
        at_times = plan.at._worth()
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
    if plan.policy == BLOCK:
        due = Due.of(plan, edges)
        rows = in_windows(due.before)
        np.add.at(planned, rows, 1)
        if factor is not None:
            if plan.at is None:
                at_times = factor(due.times, rows)
            np.add.at(worth, rows, cp * np.asarray(at_times)[:, None])
        starts, everyone = [0.0, *due.times], np.arange(mc_samples)
        if plan.age == 0.0:
            at_start = np.zeros(mc_samples, dtype=int)
            put_in(failures, everyone, np.zeros(mc_samples), at_start)
        for k, (start, gap) in enumerate(zip(starts, due.runs)):
            if k:
                put_in(
                    failures,
                    everyone,
                    np.full(mc_samples, start),
                    np.full(mc_samples, rows[k - 1]),
                    None if plan.at is None else np.full(mc_samples, k - 1),
                )
            # How long after the start each part was put in: a sum of lives,
            # which rounds by a share of itself. Many of a steep life fail so
            # soon that no clock from now would tell the next one's from it.
            after, active = np.zeros(mc_samples), everyone
            lasts, near = draw(mc_samples, k == 0), ROUNDED * (gap + plan.age)
            while True:
                fails = _fails_first(lasts, gap, near, after[active])
                active, lasts = active[fails], lasts[fails]
                since = start + after[active]
                after[active] += lasts
                when = start + after[active]
                its = within(when, since)
                inside = its < windows
                active, when, its = active[inside], when[inside], its[inside]
                if not len(active):
                    break
                tally(failures, active, when, cu, its)
                put_in(failures, active, when, its)
                lasts, near = draw(len(active), False), ROUNDED * after[active]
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
        failed = _fails_first(life_left[active], until, within.near)
        ends = t[active] + np.where(failed, life_left[active], until)
        rows = np.where(failed, within(ends, t[active]), within(ends))
        inside = rows < windows
        active, failed = active[inside], failed[inside]
        ends, rows = ends[inside], rows[inside]
        tally(failures, active[failed], ends[failed], cu, rows[failed])
        tally(planned, active[~failed], ends[~failed], cp, rows[~failed])
        put_in(failures, active, ends, rows)
        t[active] = ends
        age[active] = 0.0
        life_left[active] = draw(len(active), False)
    return found(failures, planned)


def _simulate_calendar(
    plan: _Plan,
    within: _Within,
    windows: int,
    draw: Callable,
    tally: Callable,
    with_dead: Callable,
    mc_samples: int,
    cu: float,
):
    """``_simulate`` under a calendar policy: each cycle ends in a failure
    or at the planned replacement the policy fixes for a unit put in when
    the cycle starts (the part in now: put in ``age`` before 0)."""
    policy = plan.calendar
    failures = np.zeros((windows, mc_samples), dtype=int)
    by_kind: dict = {}
    t = np.zeros(mc_samples)
    put_in = np.full(mc_samples, -plan.age)
    life_left = draw(mc_samples, True)
    active = np.arange(mc_samples)
    if plan.age == 0.0:
        with_dead(failures, active, t, np.zeros(mc_samples, dtype=int))
    while len(active):
        due = [
            policy._next_planned(put_in[r], max(put_in[r], 0.0))
            for r in active
        ]
        planned_at = np.array([d[0] for d in due])
        lasts, gap = life_left[active], planned_at - t[active]
        failed = _fails_first(lasts, gap, within.near)
        ends = np.where(failed, t[active] + lasts, planned_at)
        rows = np.where(failed, within(ends, t[active]), within(ends))
        inside = rows < windows
        its = failed & inside
        tally(failures, active[its], ends[its], cu, rows[its])
        for k in np.flatnonzero(~failed & inside):
            _, price, kind = due[k]
            if kind not in by_kind:
                by_kind[kind] = (
                    float(price),
                    np.zeros((windows, mc_samples), dtype=int),
                )
            one = slice(k, k + 1)
            tally(by_kind[kind][1], active[one], ends[one], price, rows[one])
        active, ends, rows = active[inside], ends[inside], rows[inside]
        with_dead(failures, active, ends, rows)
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
    failures and ``j`` planned replacements, the same from grids twice as
    coarse, any chance dropped on the way, for a calendar policy the counts
    by kind and, where the finest grid there is leaves some chance unsure
    (``TOLD``), the likeliest such and the share of it that it may be off
    by."""

    P: np.ndarray
    coarse: np.ndarray
    dropped: float = 0.0
    by_kind: Optional[_ByKind] = None
    unsure: Optional[Tuple[float, float]] = None

    def on_both_grids(self) -> np.ndarray:
        """``P`` and ``coarse``, stacked, each as large as the larger."""
        return _padded(self.P, self.coarse)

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
        what the chances lack of 1, or have too much, and any left out."""
        fine, coarse = self.on_both_grids()
        missing = abs(1.0 - float(self.P.sum())) + self.dropped
        return float(np.abs(fine - coarse).max()) + missing


def in_the_limit(
    tables: Callable[[int], List[np.ndarray]],
    finest: Callable[[int], bool],
    powers: Tuple[float, ...] = (2.0,),
) -> List[_Counted]:
    """The tables of chances that ``tables(m)`` works out on a grid halved
    ``m`` times, as its step goes to 0.

    From each grid and the one before it, Richardson's step takes off an
    error that falls as the step to each of ``powers``, one after another.
    The grid is halved until two tables found so agree on every chance, to
    ``CLOSE`` of it or of ``SMALL``, or until ``finest(m)`` says that the
    next would be too fine. (They are compared as they are: where a grid is
    too coarse for a chance the step can overshoot 0, and two such, cut
    there, would seem to agree.)"""
    m = 0
    last: List[List[np.ndarray]] = []
    while True:
        new = [tables(m)]
        for power, coarse in zip(powers, last):
            pairs = [_padded(f, c) for f, c in zip(new[-1], coarse)]
            new.append([f + (f - c) / (2.0**power - 1.0) for f, c in pairs])
        if last:
            pairs = [_padded(f, c) for f, c in zip(new[-1], last[-1])]
            settled = len(last) > len(powers) and all(
                (abs(f - c) <= CLOSE * np.maximum(f, SMALL)).all()
                for f, c in pairs
            )
            if settled or finest(m):
                return [_found(f, c) for f, c in pairs]
        m, last = m + 1, new


def _padded(P: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Two tables of chances, stacked, each as large as the larger."""
    out = np.zeros((2, *np.maximum(P.shape, other.shape)))
    for into, table in zip(out, (P, other)):
        into[: table.shape[0], : table.shape[1]] = table
    return out


def _padded_rows(P: np.ndarray, column: np.ndarray, planned: int) -> tuple:
    """``P`` with its first ``planned`` columns, and the ``column`` after
    them, of as many rows as the longer has."""
    rows = max(len(P), len(column))
    out = np.zeros((rows, planned)), np.zeros((rows, 1))
    out[0][: P.shape[0], : P.shape[1]] = P
    out[1][: len(column)] = column
    return out


def _that_add_up(P: np.ndarray) -> Tuple[np.ndarray, float]:
    """The chances ``P``, worked out on grids of their own, with the likeliest
    as what the others leave of 1, and by how much they did not add up."""
    lack = 1.0 - float(P.sum())
    P.flat[np.argmax(P)] += lack
    return P, abs(lack)


def _found(P: np.ndarray, last: np.ndarray) -> _Counted:
    """The chances ``P``, and those before them, with what is unsure of
    them. One below 0, by no more than the two are apart, is next to none,
    and 0 is nearer it."""
    apart = np.abs(P - last)
    far = apart > TOLD * np.maximum(P, LEAST)
    unsure = None
    if far.any():
        size = np.maximum(np.maximum(np.abs(P), np.abs(last)), LEAST)
        at = np.argmax(np.where(far, size, 0.0))
        unsure = float(size.flat[at]), float((apart / size).flat[at])
    P, last = np.maximum(P, 0.0), np.maximum(last, 0.0)
    return _Counted(P, last, unsure=unsure)


def _warn_unsure(unsure: List[Tuple[float, float, float, float]]) -> None:
    """Says, once, how sure the chances in windows are that the finest grid
    leaves unsure: each the likeliest such, the share of it that it may be
    off by, and the window's start and end."""
    chance, share, start, end = max(unsure)
    others = f" (and in {len(unsure) - 1} more)" if unsure[1:] else ""
    warnings.warn(
        f"Not every chance of a number of failures between {start:g} and "
        f"{end:g}{others} is sure to {TOLD:.1%} of itself, on the finest "
        f"grid there is: the likeliest that is not, {chance:.2g}, may be "
        f"{share:.1%} off. Those that are likelier are sure. Ask for a "
        "shorter window, or for method='simulate' and its standard errors.",
        stacklevel=outside_level(),
    )


def _all_failed(
    counts: _Counted, new: bool, dead: float, in_place: bool
) -> _Counted:
    """``counts`` of the parts that worked as they were put in, with those
    dead on arrival: ``new`` where one is put in as the window starts, and
    ``in_place`` where that is the only one, repaired where it is."""
    if not dead:
        return counts

    def more(P: np.ndarray, planned: np.ndarray) -> np.ndarray:
        if in_place:
            return or_one_more(P, dead) if new else P
        return with_dead(P, planned, int(new), dead)

    P, coarse = (
        more(P, np.arange(P.shape[1])) for P in (counts.P, counts.coarse)
    )
    by_kind = counts.by_kind
    if by_kind is not None:
        by_vector = {
            vector: more(column[:, None], np.array([sum(vector)]))[:, 0]
            for vector, column in by_kind.by_vector.items()
        }
        by_kind = by_kind._replace(by_vector=by_vector)
    return counts._replace(P=P, coarse=coarse, by_kind=by_kind)


class _Counter:
    """The counts of a part on ``plan`` in windows of ``[0, span)``, each
    worked out by a call, on a grid of about ``step`` at first (``cache``
    keeps what the calls share, a fleet's too)."""

    def __init__(self, part, plan: _Plan, edges: np.ndarray, cache: dict):
        self.plan, self.edges, self.cache = plan, edges, cache
        self.life = _Life(part, plan.age)
        span = float(edges[-1])
        self.due, every = Due.of(plan, edges), plan.every
        if plan.policy == CALENDAR:
            from repyability.maintenance._window_calendar import grid_step

            self.step = grid_step(plan.calendar)
            return
        if plan.policy == BLOCK:
            every, span = math.inf, min(float(np.max(self.due.runs)), span)
        if "cycles" not in cache:
            cache["cycles"] = Cycles(part.reliability, every)
        self.cycles = cache["cycles"]
        self.cycles.span = max(self.cycles.span, span)
        # What the grid is as long as at most: the span or, with many
        # intervals in it, some of them.
        self.length = min(span, _INTERVALS * every)
        self.step = _step(self.life, part, self.length, cache)

    def __call__(self, i: int, j: int) -> _Counted:
        """The counts from the ``i``-th edge to the ``j``-th."""
        age, edges, stood = self.plan.age, self.due.edges, self.due.stood
        at_once = edges[i] == edges[j]
        if at_once and stood[i] == stood[j]:
            return self._at_once(i, j)
        if self.plan.policy == CALENDAR:
            return self._by_calendar(i, j)
        cycles = self.cycles
        jumps = cycles.jumps.size > 0 and edges[j] > 0.0
        if at_once and not jumps:
            return self._at_once(i, j)

        def cuts(beside: float) -> List[Cut]:
            cut = self.due.cut(age, i, j, beside)
            if self.plan.policy == BLOCK:
                return _stretches(cut, beside)
            return [cut]

        def table(h: float) -> np.ndarray:
            # (Where many fail at once, the grid has that instant and the
            # edges in the middle of its cells and on their ends.)
            beside = 0.5 * h if jumps else 0.0
            if self.plan.policy == BLOCK:
                return _block_window(cycles, cuts(beside), h)
            so_far = self.due.cut(age, 0, i, beside) if i else None
            return cycles.counts(*cuts(beside), h, so_far)

        runs, times = cuts(0.0), [age, edges[i], edges[j]]
        if self.plan.policy == BLOCK:
            times = []
        # (With room for the three grids that a chance takes to settle.)
        finest = 8.0 * self.length / _MAX_STEPS
        h = cycles.step(2.0 * self.step, times, finest)
        least = min(cycles.shortest(run) for run in runs)
        while _IN_SHORTEST * h > least and h >= finest:
            h *= 0.5

        def too_fine(m: int) -> bool:
            return 2.0 ** (m + 1) * self.length > _MAX_STEPS * h

        (cut, *_), most = cuts(0.0), int(self.due.before[j])
        if (
            jumps
            or self.plan.policy == BLOCK
            or i > 0
            or not (most and cut.lengths[-1] > 0.0)
        ):
            (found,) = in_the_limit(
                lambda m: [table(0.5**m * h)],
                too_fine,
                (2.0, 1.0) if jumps else (2.0,),
            )
            return found

        # The most planned replacements there is room for: a grid of its own.
        run, left = Cycles(cycles.model, math.inf), float(cut.lengths[-1])
        run.span = left
        own = run.step(min(h, left / _STEPS_LEFT))

        def tables(m: int) -> List[np.ndarray]:
            fewer = table(0.5**m * h)[:, :most]
            return [
                fewer,
                _most_planned(run, cycles, cut, 0.5**m * own)[:, None],
            ]

        fewer, last = in_the_limit(tables, too_fine)
        (P, lack), (coarse, _) = (
            _that_add_up(np.hstack(_padded_rows(a, b, most)))
            for a, b in ((fewer.P, last.P), (fewer.coarse, last.coarse))
        )
        unsure = max(filter(None, (fewer.unsure, last.unsure)), default=None)
        return _Counted(P, coarse, dropped=lack, unsure=unsure)

    def _at_once(self, i: int, j: int) -> _Counted:
        """The counts from an edge to one at the same instant: what is due
        then, if the part known then has lasted (or, under block replacement,
        whatever has failed)."""
        made = int(self.due.before[j] - self.due.before[i])
        P = np.zeros((1, made + 1))
        lasted = 1.0
        if made and self.plan.policy == AGE:
            cut = self.due.cut(self.plan.age, 0, j)
            lasted = float(self.life.S(cut.end))
            lasted *= float(self.life.R(self.plan.every)) ** (
                len(cut.lengths) - 1
            )
        P[0, 0], P[0, made] = 1.0 - lasted, lasted
        return _Counted(P, P)

    def _by_calendar(self, i: int, j: int) -> _Counted:
        """Under a calendar policy (``_window_calendar``): from its own grid
        on, by the vector of planned replacements of each kind."""
        from repyability.maintenance._window_calendar import (
            Kinds,
            Planned,
            window_counts,
        )

        first, last = (
            (float(self.edges[e]), bool(self.due.stood[e])) for e in (i, j)
        )
        kinds = self.cache.setdefault("kinds", Kinds())
        # Each vector's column, in the order they are met, and the chance
        # that the last grid left out.
        columns: Dict[Tuple[int, ...], int] = {}
        dropped = [0.0]

        def table(h: float) -> np.ndarray:
            if h not in self.cache:
                policy, span = self.plan.calendar, float(self.edges[-1])
                self.cache[h] = Planned(policy, h, kinds, span)
            by_vector, dropped[0] = window_counts(
                self.life, self.cache[h], first, last
            )
            for vector in by_vector:
                columns.setdefault(vector, len(columns))
            rows = max(column.size for column in by_vector.values())
            P = np.zeros((rows, len(columns)))
            for vector, column in by_vector.items():
                P[:, columns[vector]] = column
            return P

        (found,) = in_the_limit(
            lambda m: [table(0.5**m * self.step)],
            lambda m: 2.0 ** (m + 1) * last[0] > _MAX_STEPS * self.step,
        )
        by_vector = {kinds.full(v): found.P[:, c] for v, c in columns.items()}
        # ``P[i, j]``, of ``j`` planned replacements of any kind.
        planned = np.array([sum(v) for v in columns])
        fine, coarse = np.zeros((2, len(found.P), 1 + int(planned.max())))
        for c, number in enumerate(planned):
            fine[:, number] += found.P[:, c]
            coarse[:, number] += found.coarse[:, c]
        by_kind = _ByKind(tuple(kinds.names), tuple(kinds.prices), by_vector)
        return _Counted(fine, coarse, dropped[0], by_kind, found.unsure)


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
    unsure = []
    for (i, j), each in zip(
        windows(range(len(edges)), whole), _counted(part, plans, edges, whole)
    ):
        window = float(edges[i]), float(edges[j])
        unsure += [(*c.unsure, *window) for c in each if c.unsure]
        yield [
            _all_failed(c, one and i == 0, dead, in_place)
            for c, one in zip(each, new)
        ]
    if unsure:
        _warn_unsure(unsure)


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
    idle = plans[0].policy == CALENDAR and not _replaces(plans, edges)
    if idle:
        plans = [plan._replace(policy=RUN_TO_FAILURE) for plan in plans]
    cache: dict = {}
    counters = [_Counter(part, plan, edges, cache) for plan in plans]
    step = min(counter.step for counter in counters)
    for counter in counters:
        counter.step = step
    for i, j in windows(range(len(edges)), whole):
        found = [counter(i, j) for counter in counters]
        if idle:  # (No planned replacement of any kind.)
            found = [
                c._replace(by_kind=_ByKind((), (), {(): c.P[:, 0]}))
                for c in found
            ]
        yield found


def _replaces(plans: List[_Plan], edges: np.ndarray) -> bool:
    """Whether a calendar policy replaces a part on any of ``plans`` in the
    windows between ``edges``: where it does not, it runs them to failure."""
    from repyability.maintenance._window_calendar import replaces

    stood = plans[0].stood
    last = float(edges[-1]), stood is not None and bool(stood[-1])
    return any(replaces(plan.calendar, plan.age, last) for plan in plans)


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


def used_by(part, every: float, resets: bool, time: float) -> np.ndarray:
    """The chance of each number of replacements of a new part by ``time``,
    each in no time: at its failures, and planned at an age of ``every`` (inf
    for none) or, if a failure does not start that again (``resets``), on the
    fixed times a multiple of ``every``."""
    plan = _Plan(RUN_TO_FAILURE, every, 0.0, None)
    if math.isfinite(every):
        plan = plan._replace(policy=AGE if resets else BLOCK)
    ((found,),) = counted(part, [plan], np.array([0.0, time]), False)
    return replacement_chances(found.P)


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
    stood: Optional[np.ndarray] = None,
) -> list:
    """A ``CostDistribution`` for each window between ``edges`` (from 0),
    the inputs checked (the work of ``cost_distribution`` and
    ``cost_by_window``); with ``whole``, the whole span's last. What falls at
    an edge is in the window that starts there, or that ends there where the
    clock has ``stood`` at it."""
    _check_part(part)
    plan = _plan(part, every, resets, age, since_renewal, calendar, at=at)
    plan = plan._replace(stood=stood)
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
