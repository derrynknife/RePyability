"""The long-run optimal replacement of a part over a calendar of
opportunities (#319, UC-13 of this package's ``README.md``): opportunity-
based age replacement (Dekker et al., early 1990s), with deterministic
periodic opportunities at prices of their own.

A planned replacement's price depends on the time (a cheap shut, a dearer
day, or none), so the state is the time and the part's age, and the best
policy is a threshold for each time: replace if the age is at least
``a*(t)``. It is worked out on a grid of ``step`` by dynamic programming
(``_sweep``): from each step, keep the part (it survives the step with a
chance ``p_j`` at age index ``j``, or fails and is replaced, as new by the
next step, at the failure price) or replace it now at the step's price.

- **A finite horizon** (``_sweep`` from zero values): backward over the
  steps. It gives the thresholds over any calendar.
- **A periodic calendar** (``_best_cycle``): policy iteration. A sweep over
  one cycle gives the best decisions where a part of each age is worth what
  it is under the last decisions, until they no longer change; discounted,
  each step by ``exp(-r step)``, the policy minimises the present value of
  every replacement from a new part at time 0, and ``r`` times it is the
  equivalent annual cost (Fox, 1966).
- **A long cycle or none** (``_sampled_rate``): the cost rate is the mean,
  over uniformly sampled times of the cycle, of the cost over a window from
  each. The policy at a time is a solve over a window from it
  (deterministic, cached).

The grid gives the decisions alone. What they cost, or a given rule does, is
worked out in ``_rule_cost`` with the opportunities at their own times and
every part of its own age: a stop laid at the grid time nearest it would
count parts as old enough that are not. Phase 2 (``_integration``) finds the
decisions in continuous time.
"""

import itertools
import math
import warnings
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, ClassVar, Dict, Optional, cast

import numpy as np

from repyability.maintenance._calendar import (
    ANYTIME,
    NUMBERED,
    Calendar,
    _common_divisor,
    _Grid,
)
from repyability.maintenance._life import (
    FAR,
    _age_where,
    _mean,
    _span,
    _survival,
    dead_cost,
    never_failing,
)
from repyability.maintenance._rule_cost import (
    AnyDay,
    Rule,
    RuleCost,
    best_rule,
    cost_to,
    discounted_cost,
    long_run_cost,
    over_a_window,
    over_many_lives,
)
from repyability.rbd._model_utils import from_age
from repyability.rbd.results import _ResultMapping
from repyability.utils import checks
from repyability.utils.wrappers import outside_level

#: Default grid: about this many steps to the mean life, put on the
#: opportunities' own grid where it can be.
STEPS_PER_LIFE = 1000
#: The most steps a cycle may have for relative value iteration; a longer
#: one is sampled.
MAX_CYCLE = 20_000
#: A window's settling length: this many of the longest gap between
#: planned options, and of a life's span.
SETTLE_GAPS = 2
SETTLE_SPANS = 3

#: The mean lives a rule, given or best, is followed for, over a cycle too
#: long to go round, and the share of the cost it may be off by unsaid.
LIVES = 1_000.0
ROUGH = 1e-3

METHODS = ("auto", "dp", "integration", "sampling")
TAILS = ("repeat", "anytime")


class _Ages:
    """A part's life on the age grid: ``p[j]``, the chance a unit of age
    ``j * step`` survives the next step (the oldest age kept as the
    oldest)."""

    def __init__(self, part, step: float, max_age: Optional[float]):
        from repyability.non_repairable import _life_of

        self.part, self.step = part, step
        self.sf = _survival(part)
        self.mean = _mean(part, self.sf)
        self.span = _span(part)
        self.never_fails = never_failing(self.sf, self.mean) > 0.0
        # (Past ``max_age`` where units still fail after it: the oldest age
        # stands for those past it, so there is nothing left to happen.)
        oldest = _age_where(self.sf, FAR, self.mean)
        size = int(math.ceil(max(oldest, max_age or 0.0) / step))
        ages = np.arange(size + 1) * step
        self.p = from_age(_life_of(part), ages, ages + step)[0]
        self.size = size


def _default_step(
    calendar: Calendar, mean: float, repeats: bool = True
) -> float:
    """About ``mean / STEPS_PER_LIFE``, but a whole fraction of the largest
    step every period (and, where it ``repeats``, the period a plan of given
    dates repeats with) lies on, so that a periodic calendar keeps its period
    on the grid whatever its offsets; and of the offsets and dates too, unless
    that makes the step far finer (below a tenth of the life's), when each is
    laid at the grid time nearest it (``_Grid``, which warns). An offset of a
    few hours on a period of days is what dates turned into model time give,
    and must not cost the period."""
    periods = [o.period for o in calendar.opportunities if o.periodic]
    if repeats and not calendar.periodic:
        periods.append(calendar._repeat())
    others = [o.offset for o in calendar.opportunities if o.periodic]
    others += [
        d for o in calendar.opportunities if not o.periodic for d in o.dates
    ]
    return _step_on(periods, others, mean)


def _step_on(periods, others, mean: float) -> float:
    """The step for ``periods``, and the ``others`` where it need not be
    far finer for them (see ``_default_step``)."""
    base = mean / STEPS_PER_LIFE
    for common in (
        _common_divisor(periods + others),
        _common_divisor(periods),
    ):
        if common is not None and common >= base / 10.0:
            return common / math.ceil(common / base)
    return base


def _sweep(
    values: np.ndarray,
    costs: np.ndarray,
    ages: "_Ages",
    failure: float,
    beta: Any = 1.0,
):
    """Backward over the steps of ``costs``, from ``values`` (the cost to
    go, by age index, after the last): each step, keep the part or
    replace it at the step's price (``inf``: no replacement).

    ``beta`` discounts a step (1: none), or each step by its own (an
    array by step, for real dates whose steps are not equally long in
    calendar time).

    Returns the age each step replaces from, in steps (-1: none), and, for
    the steps whose replacing ages are not all those from it, the ages they
    start and stop at in turn; and the values at the first step. An age
    falls between two of the grid, where keeping and replacing cost the
    same: a part is laid on the grid up to a step from its own age.
    """
    first = np.full(costs.size, -1.0)
    ranges: Dict[int, np.ndarray] = {}
    # (Those dead on arrival come before each part put in.)
    dead = dead_cost(ages.part, failure)
    p, fails, v = ages.p, 1.0 - ages.p, values
    # (Each step's values are worked out in place: new arrays of them, a step,
    # take longer than the sums.)
    keep, spare, failed = np.empty((3, values.size))
    betas = np.broadcast_to(np.asarray(beta, float), costs.shape)
    for n in range(costs.size - 1, -1, -1):
        np.multiply(p[:-1], v[1:], out=keep[:-1])
        keep[-1] = p[-1] * v[-1]
        new = failure + dead + 0.5 * (v[0] + v[1])
        keep += np.multiply(fails, new, out=failed)
        if betas[n] != 1.0:
            keep *= betas[n]
        cost = costs[n]
        if cost < math.inf:
            replace = cost + dead + keep[0]
            act = replace < keep
            if act.any():
                i = np.flatnonzero(np.diff(act, prepend=False))
                saved = keep - replace
                before = np.maximum(i - 1, 0)
                change = saved[i] - saved[before]
                with np.errstate(divide="ignore", invalid="ignore"):
                    past = np.where(i > 0, saved[i] / change, 0.0)
                edges = i - past
                first[n] = edges[0]
                if i.size > 1:
                    ranges[n] = edges
            np.minimum(keep, replace, out=keep)
        v, keep, spare = keep, spare, keep
    return first, ranges, v


def _window(grid: _Grid, start: int, n: int, ages: _Ages, failure: float):
    """A finite-horizon solve over ``n`` steps from grid index ``start``:
    the age each step replaces from, its kind, and the ages that
    replace where they are not a threshold's (``_sweep``)."""
    costs, kinds = grid.prices(start, n)
    first, ranges, _ = _sweep(np.zeros(ages.size + 1), costs, ages, failure)
    return first, kinds, ranges


def _differ(first, kinds, first2, kinds2) -> np.ndarray:
    """The steps at which two decisions differ: another kind, or ages that
    replace from another point of the grid."""
    return np.flatnonzero(
        (np.ceil(first) != np.ceil(first2)) | (kinds != kinds2)
    )


def _decided_rule(
    grid: _Grid, first, kinds, ranges, start: int, end: float
) -> Rule:
    """The grid's decisions from its index ``start`` (the age each
    step replaces from and its kind, and its ``ranges``) as a rule at the
    opportunities' own times, from 0 at ``start`` to ``end``."""
    step, n = grid.step, first.size
    begin = start * step

    def stretches(i):
        """The ages from and until which step ``i`` replaces."""
        if i in ranges:
            edges = np.append(ranges[i] * step, math.inf)
            return list(zip(edges[::2], edges[1::2]))
        return [(first[i] * step if first[i] >= 0 else math.inf, math.inf)]

    rows = []
    for k, o in enumerate(grid.calendar.opportunities):
        at = grid._dates(o, begin - step, begin + end + step) - begin
        for t, i in zip(at, np.rint(at / step).astype(np.int64).tolist()):
            if 0 <= i < n and kinds[i] == k:
                rows += [
                    (max(t, 0.0), a, b, o.cost, o.name, False)
                    for a, b in stretches(i)
                ]
    any_day = np.flatnonzero((kinds == len(grid.names) - 1) & (first >= 0))
    rows += [
        (i * step, a, b, grid.anytime, ANYTIME, True)
        for i in any_day.tolist()
        for a, b in stretches(i)
    ]
    return Rule.of(rows)


def _by_kind(names, anytime, found: RuleCost, time: float = 1.0):
    """Each kind of replacement's rate and cost a unit of time, failures
    as ``"failure"``, from what a rule costs over ``time``."""
    shown = [n for n in names if n != ANYTIME or anytime is not None]
    shown.append("failure")
    return (
        {n: found.rates.get(n, 0.0) / time for n in shown},
        {n: found.costs.get(n, 0.0) / time for n in shown},
    )


class _Thresholds:
    """Where a policy's thresholds come from: ``at(index)`` gives the
    first replacing age index and the kind of replacement at grid
    indices; ``horizon`` is the steps within which a step that replaces
    comes, if any does (a cycle; a window's settling length)."""

    horizon: int

    def at(self, index: np.ndarray):  # pragma: no cover - interface
        raise NotImplementedError


class _CycleTable(_Thresholds):
    """Thresholds repeating every cycle, and the long-run chance of a
    planned replacement at each step."""

    def __init__(self, first, kinds, chance):
        self.first, self.kinds, self.chance = first, kinds, chance
        self.horizon = first.size

    def chances(self, n: int) -> np.ndarray:
        return self.chance[np.mod(np.arange(n), self.first.size)]

    def at(self, index):
        where = np.mod(index, self.first.size)
        return self.first[where], self.kinds[where]


class _WindowTable(_Thresholds):
    """Thresholds from finite-horizon solves: a table from 0, and past it
    blocks of steps, each solved over a window long enough for its end
    not to reach the block's decisions (cached)."""

    def __init__(self, grid, ages, failure, settle, first, kinds):
        self.grid, self.ages, self.failure = grid, ages, failure
        self.settle = settle
        self.first, self.kinds = first, kinds
        self.block = max(settle, 1024)
        self.blocks: Dict[int, tuple] = {}
        self.horizon = max(settle, 1)

    def _block(self, b: int):
        if b not in self.blocks:
            f, k, _ = _window(
                self.grid,
                b * self.block,
                self.block + self.settle,
                self.ages,
                self.failure,
            )
            self.blocks[b] = (f[: self.block], k[: self.block])
        return self.blocks[b]

    def chances(self, n: int) -> np.ndarray:
        """The chance of a planned replacement at each of the first ``n``
        steps, from a new unit at 0."""
        first, kinds = self.at(np.arange(n))
        step = self.grid.step
        rule = _decided_rule(self.grid, first, kinds, {}, 0, n * step)
        return cost_to(self.ages.part, rule, self.failure, n * step).at(
            step, n
        )

    def at(self, index):
        index = np.asarray(index, np.int64)
        first = np.empty(index.shape)
        kinds = np.empty(index.shape, np.int64)
        table = self.first.size
        inside = (index >= 0) & (index < table)
        first[inside] = self.first[index[inside]]
        kinds[inside] = self.kinds[index[inside]]
        outside = ~inside
        if outside.any():
            blocks = np.floor_divide(index, self.block)
            for b in np.unique(blocks[outside]):
                f, k = self._block(int(b))
                here = outside & (blocks == b)
                first[here] = f[index[here] - b * self.block]
                kinds[here] = k[index[here] - b * self.block]
        return first, kinds


#: Steps a policy looks ahead at once for a unit's next planned
#: replacement.
_CHUNK = 1024


@dataclass(frozen=True)
class PlannedReplacement(_ResultMapping):
    """A unit's next planned replacement on a calendar policy: returned by
    [`CalendarPolicy.next_replacement`][repyability.CalendarPolicy.next_replacement].

    Attributes
    ----------
    time : float
        When, in the calendar's time (``inf``: no planned replacement
        comes, as after the last date of a plan with none on any day).
    kind : str or None
        The opportunity it falls at (``"anytime"`` for a day with no
        shut); None if none.
    price : float or None
        What the replacement costs there; None if none.
    """

    time: float
    kind: Optional[str]
    price: Optional[float]


@dataclass(frozen=True)
class CalendarPolicy(_ResultMapping):
    """The long-run optimal replacement policy of a part over a calendar
    of opportunities. Returned by
    [`NonRepairable.optimal_opportunity_policy`][repyability.NonRepairable.optimal_opportunity_policy].

    At each opportunity the policy replaces the part if it is at least a
    threshold age, which depends on the time: a shut shortly before a
    cheaper one waits for an older part than one long before it.
    ``schedule()`` lists the thresholds with the long-run chance of a
    replacement at each, ``next_replacement(age)`` says when a unit in
    service will be replaced, and ``replacement_rates`` and
    ``cost_rates`` say what the policy does and costs in the long run,
    by kind.

    Attributes
    ----------
    cost_rate : float
        The long-run average cost a unit of time, ``g``, whatever the
        start.
    cost_rate_se : float or None
        Its standard error, where it is estimated by sampling or is a mean
        over part of a cycle too long to go round (None where it is worked
        out).
    replacement_rates : dict
        Replacements a unit of time in the long run, by kind: each
        opportunity's name, ``"anytime"`` (a day with no shut, where the
        calendar allows one) and ``"failure"``. A kind the policy never
        uses has 0. As exact as the cost rate where that is worked out
        (``basis`` ``"exact"``); otherwise, with the schedule's chances,
        estimates from a new unit run in, with no standard error (only
        ``cost_rate_se`` has one): a sampled policy's move with the seed.
    cost_rates : dict
        What each kind costs a unit of time in the long run (its rate
        times its price); they sum to ``cost_rate``.
    method : str
        ``"dp"`` (dynamic programming on the grid), ``"integration"``
        (between opportunities in continuous time) or ``"sampling"``
        (sampled windows of a long cycle).
    basis : str
        ``"exact"`` (what the thresholds cost, worked out),
        ``"differenced"`` (from a long finite horizon) or ``"sampled"``;
        the rates by kind are estimated from a new unit run in, where the
        cost rate is not exact.
    step : float or None
        The grid's step, sized from the life and put on the opportunities'
        times (None for integration, which has none).
    period : float or None
        The time after which the thresholds repeat (None if they do not,
        or too long to keep).
    determined_until : float or None
        For a calendar with given dates: the first time at which the
        policy depends on how the calendar goes on after its last date
        (repeating it, or leaving only replacement on any day). None for a
        periodic calendar.
    threshold_only : bool
        Whether, at every time worked out, the ages that replace are all
        those from the first (else the threshold is the youngest that
        replaces, and some older ones do not: a life whose hazard falls;
        the rates by kind then take every age from the youngest).
    settings : dict
        How it was worked out: the calendar's tail, improvements,
        samples, windows.
    life : dict or None
        The saved form of the life it was worked out for (as the
        diagrams save a model), which a
        [`RepairableRBD`][repyability.RepairableRBD] component given the
        policy must have; None where the life does not save.
    discount_rate : float
        The continuous discount rate per unit of the calendar's time the
        policy was chosen at (0: none, the long-run average). Discounted,
        the policy minimises ``npv``, and ``cost_rate``, the rates by kind
        and the schedule's chances are still the long-run (undiscounted)
        figures of the policy chosen.
    npv : float
        The present value at time 0 of every replacement, forever, from a
        new part put in then; ``inf`` with no discounting.
    eac : float
        The equivalent annual cost, ``discount_rate * npv``: the steady
        cost a unit of time worth the same. With no discounting,
        ``cost_rate``.

    Examples
    --------
    A bearing with a Weibull life (scale 1000 days, shape 2.5), shuts
    every 91 days at 3 and every 364 days at 1, no replacement between
    them, and 20 at a failure:

    >>> import surpyval as surv
    >>> from repyability import NonRepairable, Opportunities, Opportunity
    >>> bearing = NonRepairable(
    ...     surv.Weibull.from_params([1000.0, 2.5]),
    ...     unplanned_cost=20.0,
    ...     opportunity_costs={"quarterly": 3.0, "annual": 1.0},
    ... )
    >>> shuts = Opportunities(
    ...     [
    ...         Opportunity("quarterly", period=91.0),
    ...         Opportunity("annual", period=364.0),
    ...     ],
    ...     any_day=False,
    ... )
    >>> policy = bearing.optimal_opportunity_policy(shuts)
    >>> policy.method, policy.basis, policy.period
    ('dp', 'exact', 364.0)
    >>> round(policy.cost_rate * 364, 3)
    2.527
    >>> {k: round(v * 364, 3) for k, v in policy.replacement_rates.items()}
    {'quarterly': 0.0, 'annual': 0.962, 'failure': 0.078}
    >>> policy.next_replacement(age=300.0, now=200.0)
    PlannedReplacement(time=364.0, kind='annual', price=1.0)
    """

    # Bound after construction (``_bind``), not fields: where the
    # thresholds come from, the kinds' names, the calendar's grid and the
    # oldest age worked out.
    _table: ClassVar[Any] = None
    _names: ClassVar[Any] = None
    _grid: ClassVar[Any] = None
    _oldest: ClassVar[Any] = None

    cost_rate: float
    cost_rate_se: Optional[float]
    replacement_rates: Dict[str, float]
    cost_rates: Dict[str, float]
    method: str
    basis: str
    step: Optional[float]
    period: Optional[float]
    determined_until: Optional[float]
    threshold_only: bool
    settings: Dict[str, Any] = field(default_factory=dict)
    life: Optional[dict] = None
    discount_rate: float = 0.0
    npv: float = math.inf
    eac: Optional[float] = None

    @property
    def prices(self):
        """How the opportunities were priced for the part
        ([`OpportunityPrices`][repyability.OpportunityPrices]): each
        opportunity's price and where it came from, any other day's and a
        failure's, and the opportunities not used and why. None where
        the policy was not worked out from opportunities."""
        return self.__dict__.get("_prices")

    def to_dict(self) -> dict:
        """The result as plain data, ready for ``json.dumps``, with its
        ``prices`` where it has them.

        Returns
        -------
        dict
            The fields, as plain data.
        """
        out = super().to_dict()
        if self.prices is not None:
            out["prices"] = self.prices.to_dict()
        return out

    def __post_init__(self):
        if self.eac is None:
            object.__setattr__(self, "eac", self.cost_rate)

    def _bind(self, table, names, grid=None, oldest=None) -> "CalendarPolicy":
        object.__setattr__(self, "_table", table)
        object.__setattr__(self, "_names", names)
        object.__setattr__(self, "_grid", grid)
        object.__setattr__(self, "_oldest", oldest)
        return self

    def _next_planned(self, installed: float, after: float):
        """When a unit put in at ``installed`` is next replaced on the
        policy, at or after ``after`` (strictly after, if put in then):
        its time, price and kind (the opportunity's own name, one with
        several times in the cycle included), ``(inf, 0.0, None)`` if no
        step replaces it. A unit past the oldest age the policy was worked out
        to is past every threshold, so it is replaced at the first step
        that replaces at all: the search runs to where the unit reaches
        that age, or a horizon ahead (a cycle, a window's settling
        length) if it already has. What a ``RepairableRBD`` component on
        a ``"calendar"`` preventive policy asks at each of its
        renewals."""
        time, price, kind = self._next_kind(installed, after)
        return time, price, kind and kind.split(NUMBERED)[0]

    def _next_kind(self, installed: float, after: float):
        if self._grid is None:
            return self._table.next_planned(installed, after, self._oldest)
        step = cast(float, self.step)
        if after <= installed:
            n = int(math.floor(after / step + 1e-9)) + 1
        else:
            n = int(math.ceil(after / step - 1e-9))
        limit = int(math.ceil((installed + self._oldest) / step)) + 1
        limit = max(limit, n + self._table.horizon)
        while n <= limit:
            index = np.arange(n, min(n + _CHUNK, limit + 1))
            first, kinds = self._table.at(index)
            ages = index * step - installed
            due = (first >= 0) & (ages >= first * step - 1e-9 * step)
            if due.any():
                at = int(np.argmax(due))
                i = int(index[at])
                price, _ = self._grid.prices(i, 1)
                return i * step, float(price[0]), self._names[kinds[at]]
            n += _CHUNK
        return math.inf, 0.0, None

    def _planned_price(self, t: float) -> float:
        """The price of a planned replacement at time ``t``, whatever the
        unit's age: the opportunity's if one falls there (on a grid, the
        one laid at the grid time nearest ``t``), else the calendar's
        price on any day; ``inf`` where the calendar allows none. What a
        ``RepairableRBD`` component on a ``"calendar"`` preventive policy
        is charged when a stop of its maintenance group renews it early
        (#349)."""
        if self._grid is None:
            return self._table.price_at(t)
        step = cast(float, self.step)
        price, _ = self._grid.prices(int(np.rint(t / step)), 1)
        return float(price[0])

    def _threshold(self, t):
        """The threshold age at time (or times) ``t``: ``inf`` where no
        replacement is open, or none pays (for the tests and the
        diagrams)."""
        times = checks.real_array(t, "t")
        index = (
            times
            if self.step is None
            else np.rint(times / self.step).astype(np.int64)
        )
        values, _ = self._table.at(np.ravel(index))
        if self.step is not None:
            values = np.where(values >= 0, values * self.step, math.inf)
        out = np.asarray(values, float).reshape(np.shape(index))
        return float(out) if out.ndim == 0 else out

    def next_replacement(self, age, now=0.0) -> PlannedReplacement:
        """When the unit in service, ``age`` old at time ``now``, will be
        replaced on the policy, if it does not fail first: the first
        time, at or after now, at which a planned replacement is open
        and the unit is at least its threshold. A unit older than the
        oldest age the policy was worked out to (``settings["max_age"]``)
        is past every threshold, and is replaced at the next
        opportunity, or on any day now where the calendar allows one.

        Parameters
        ----------
        age : float
            The unit's age now, at least 0 (0: just put in, so not
            replaced again now).
        now : float, optional
            The time now, in the calendar's time, by default 0.

        Returns
        -------
        PlannedReplacement
            When, at which opportunity, and at what price.
        """
        if not (checks.is_number(age) and 0.0 <= float(age) < math.inf):
            raise ValueError(f"age must be a number, at least 0; got {age!r}.")
        if not (checks.is_number(now) and math.isfinite(float(now))):
            raise ValueError(f"now must be a finite number; got {now!r}.")
        now = float(now)
        time, price, kind = self._next_planned(now - float(age), now)
        if kind is None:
            return PlannedReplacement(math.inf, None, None)
        return PlannedReplacement(float(time), kind, float(price))

    def schedule(self, kinds=(), until=None) -> list:
        """The planned replacements open from time 0 up to ``until``, with
        each one's threshold and the chance the policy replaces the unit
        there.

        Parameters
        ----------
        kinds : tuple of str, optional
            The kinds to list, by name; by default every opportunity.
            ``"anytime"`` among them lists the days with only a replacement
            on any day open too.
        until : float, optional
            The time to list them up to (not including). By default the
            period over which the thresholds repeat, or the end of a
            calendar's given dates; give it where there is neither.

        Returns
        -------
        list of (float, str, float, float)
            Each as ``(time, kind, threshold, chance)``: replace the unit
            there if it is at least ``threshold`` old, which happens with
            ``chance`` in the long run (a periodic calendar's), or from a
            new unit at 0 (given dates, or a cycle too long to keep). An
            opportunity the policy never uses has a chance of 0.
        """
        if until is None:
            until = self.period or self.settings.get("table_until")
            if until is None:
                raise ValueError(
                    "The policy does not repeat: give until, the time to "
                    "list the opportunities up to."
                )
        if not (checks.is_number(until) and 0.0 < float(until) < math.inf):
            raise ValueError(
                f"until must be a number, more than 0; got {until!r}."
            )
        wanted = set(kinds) if kinds else None
        unknown = (wanted or set()) - set(self._names)
        if unknown:
            raise ValueError(
                f"Unknown kinds {sorted(unknown)}: the calendar's are "
                f"{self._names}."
            )
        if self.step is None:
            return self._table.schedule(float(until), wanted)
        n = int(math.ceil(float(until) / self.step - 1e-9))
        first, kind = self._table.at(np.arange(n))
        chance = self._table.chances(n)
        out = []
        for i in np.flatnonzero(kind >= 0):
            name = self._names[kind[i]]
            if wanted is None and name == ANYTIME:
                continue
            if wanted is not None and name not in wanted:
                continue
            age = first[i] * self.step if first[i] >= 0 else math.inf
            out.append(
                (float(i * self.step), name, float(age), float(chance[i]))
            )
        return out


def _resolve_step(step, calendar, part, repeats: bool = True) -> float:
    if step is None:
        sf = _survival(part)
        return _default_step(calendar, _mean(part, sf), repeats)
    if not (checks.is_number(step) and 0.0 < float(step) < math.inf):
        raise ValueError(f"step must be a number, more than 0; got {step!r}.")
    return float(step)


def _settle(grid: _Grid, ages: _Ages) -> int:
    """A window's settling length, in steps: the policy at a time depends
    on the calendar this far ahead of it, no further."""
    calendar = grid.calendar
    gaps = [o.period for o in calendar.opportunities if o.periodic]
    if grid.repeat is not None:
        gaps.append(grid.repeat)
    if grid.plan_end is not None:
        gaps.append(abs(grid.plan_end))
    longest = max(gaps, default=0.0)
    length = SETTLE_GAPS * longest + SETTLE_SPANS * ages.span
    return int(math.ceil(length / grid.step))


def optimal_calendar_policy(
    part,
    calendar,
    *,
    step=None,
    max_age=None,
    method="auto",
    tail="repeat",
    mc_samples=64,
    seed=None,
    discount_rate=0.0,
    horizon=None,
) -> CalendarPolicy:
    """The work of ``NonRepairable.optimal_opportunity_policy`` (see
    there). ``horizon`` (a model time) takes the lowest net present cost
    to it instead of the long run (``_horizon.model_horizon_policy``)."""
    from repyability.maintenance._horizon import (
        model_horizon_policy,
        ready_model_text,
    )
    from repyability.maintenance._options import (
        discount_rate as _discount_rate,
    )

    if not isinstance(calendar, Calendar):
        raise TypeError(f"calendar must be a Calendar; got {calendar!r}.")
    checks.one_of("method", method, METHODS)
    checks.one_of("tail", tail, TAILS)
    rate = _discount_rate(discount_rate)
    if max_age is not None and not (
        checks.is_number(max_age) and 0.0 < float(max_age) < math.inf
    ):
        raise ValueError(
            f"max_age must be a number, more than 0; got {max_age!r}."
        )
    failure, anytime = calendar._prices(part)
    if not calendar.opportunities and anytime is None:
        allowed = (
            "its anytime is None"
            if calendar.anytime is None
            else "the part has no planned_cost for its anytime"
        )
        raise ValueError(
            "The calendar allows no planned replacement (no opportunities, "
            f"and none on any day: {allowed}), so there is no policy to "
            "find but running to failure: give the part a planned_cost, or "
            "the calendar opportunities or an anytime price."
        )
    dated = not calendar.periodic
    life = _saved_life(part)
    if horizon is not None:
        end = _horizon_time(horizon)
        if method not in ("auto", "dp"):
            raise ValueError(
                "A horizon is its own route, a backward sweep on the grid "
                "over every opportunity as it falls: give horizon= with "
                f"method='auto' (or 'dp'), not method={method!r}."
            )
        return model_horizon_policy(
            part,
            calendar,
            anytime,
            failure,
            # (To a horizon, given dates are not taken again after the last.)
            _resolve_step(step, calendar, part, repeats=False),
            None if max_age is None else float(max_age),
            end,
            rate,
            life,
        )
    if rate > 0.0:
        _require_discountable(calendar, method, rate, part)
    if method == "integration":
        from repyability.maintenance._integration import integrated_policy

        if anytime is not None:
            raise NotImplementedError(
                "method='integration' works between opportunities, with no "
                "replacement on any day; this calendar has one (anytime "
                f"{anytime:g}): use method='dp', or anytime=None."
            )
        return integrated_policy(
            part,
            calendar,
            failure,
            max_age=max_age,
            tail=tail,
            life=life,
            discount_rate=rate,
        )
    step = _resolve_step(step, calendar, part)
    ages = _Ages(part, step, None if max_age is None else float(max_age))
    grid = _Grid(calendar, anytime, step, tail=tail if dated else None)
    names = grid.names
    settle = _settle(grid, ages)
    short = grid.cycle is not None and grid.cycle <= MAX_CYCLE
    if rate > 0.0:
        if not short:
            raise NotImplementedError(
                f"{_long_cycle_words(grid)}, too long to discount over "
                "exactly. Give "
                + ready_model_text(rate, ages.span, _cycle_time(grid))
                + ": the lowest net present cost to then, on every "
                "opportunity as it falls; or give opportunities whose "
                "periods share a shorter cycle."
            )
        return _cycle_policy(grid, ages, failure, names, life, rate)
    if method == "auto":
        if not dated and not short:
            raise NotImplementedError(
                f"{_long_cycle_words(grid)}, too long to work out exactly. "
                "Give "
                + ready_model_text(
                    0.0, ages.span, _cycle_time(grid), step=grid.step
                )
                + ", the lowest total cost to then, worked out exactly; or "
                "method='sampling', which estimates the cost rate over "
                f"mc_samples ({mc_samples}) windows of the cycle, each an "
                "exact solve that may take a second or more (cost_rate_se "
                "says how close the rate is; the rates by kind are "
                "estimates with no standard error)."
            )
        method = "dp"
    if method == "sampling":
        if dated:
            raise NotImplementedError(
                "method='sampling' samples times of a periodic calendar; "
                "this one has given dates: use method='dp'."
            )
        if (
            mc_samples is None
            or not checks.is_whole(mc_samples)
            or int(mc_samples) < 2
        ):
            raise ValueError(
                f"mc_samples must be a whole number, at least 2; got "
                f"{mc_samples!r}."
            )
        return _sampled_policy(
            grid,
            ages,
            failure,
            settle,
            int(mc_samples),
            seed,
            names,
            life,
        )
    if not dated and short:
        return _cycle_policy(grid, ages, failure, names, life)
    if not dated:
        return _differenced_policy(grid, ages, failure, settle, names, life)
    return _dated_policy(
        part, calendar, anytime, ages, failure, settle, tail, names, life
    )


def _saved_life(part) -> Optional[dict]:
    """The saved form of the part's life, for the policy to carry (a
    ``RepairableRBD`` component given the policy must have that life);
    None where it does not save."""
    from repyability.rbd.serialisation import serialise_model

    try:
        return serialise_model(part.reliability)
    except (NotImplementedError, TypeError, ValueError):
        return None


def _horizon_time(horizon) -> float:
    """A horizon in model time, checked: a number more than 0."""
    if not (checks.is_number(horizon) and 0.0 < float(horizon) < math.inf):
        raise ValueError(
            "horizon must be a time in the calendar's own time (a number "
            f"more than 0) for opportunities in model time; got {horizon!r}."
        )
    return float(horizon)


def _cycle_time(grid: _Grid) -> Optional[float]:
    return None if grid.cycle is None else grid.cycle * grid.step


def _long_cycle_words(grid: _Grid) -> str:
    return (
        f"The calendar repeats only after {grid.cycle:,} steps of the grid "
        f"({_cycle_time(grid):,.6g} in its time), more than {MAX_CYCLE:,}"
    )


def _require_discountable(calendar, method, rate: float, part) -> None:
    """Refuse, with a ready horizon to give instead, a calendar or method
    whose long run is not discounted exactly here."""
    from repyability.maintenance._horizon import ready_model_text

    end = None if calendar.periodic else calendar.plan_end
    ready = ready_model_text(rate, _span(part), end=end)
    if method == "sampling":
        raise NotImplementedError(
            "method='sampling' estimates a long-run average from sampled "
            "windows, not a present value from now, so it takes no "
            f"discount_rate. Give {ready}: the lowest net present cost to "
            "then; or method='dp' (or 'auto') where the calendar repeats on "
            "a short cycle; or leave discount_rate at 0."
        )
    if not calendar.periodic:
        raise NotImplementedError(
            "A calendar of given dates does not repeat, so there is no long "
            f"run to discount over exactly. Give {ready}: the lowest net "
            "present cost to then, on the dates as given and nothing "
            "assumed after them; or leave discount_rate at 0 (the long-run "
            "average, the plan repeated past its last date)."
        )


def _best_cycle(grid, ages, failure, start: int, rate: float):
    """The best decisions of a cycle that repeats from the grid's index
    ``start``: the age each step replaces from and its kind, the ages
    that replace where they are no threshold's, the rule they are, and how
    often it was improved."""
    costs, kinds = grid.prices(start, grid.cycle)
    length = grid.cycle * grid.step
    if ages.never_fails and rate <= 0.0:
        # One of the units that never fail is in place for good in the end:
        # nothing is worth replacing.
        first = np.full(costs.size, -1.0)
        rule = _decided_rule(grid, first, kinds, {}, start, length)
        return first, kinds, {}, rule, 0
    beta = math.exp(-rate * grid.step)

    def decide(after):
        first, ranges, before = _sweep(after, costs, ages, failure, beta)
        last = first.copy()
        last[list(ranges)] = [edges[-1] for edges in ranges.values()]
        limits = np.concatenate([first, last])
        limits = np.where(limits >= 0, limits * ages.step, math.inf)
        return (first, ranges), limits, before

    def rule_of(decided):
        first, ranges = decided
        return _decided_rule(grid, first, kinds, ranges, start, length)

    decided, improved = best_rule(
        decide,
        rule_of,
        ages.part,
        failure,
        length,
        rate,
        np.arange(ages.size + 1) * ages.step,
    )
    first, ranges = decided
    rule = rule_of(decided)
    return first, kinds, ranges, rule, improved


def _cycle_policy(
    grid, ages, failure, names, life, rate: float = 0.0
) -> CalendarPolicy:
    """A periodic calendar of a short cycle: relative value iteration over
    it, or with a discount ``rate`` (continuous, a unit of the calendar's
    time) discounted value iteration, the policy chosen then priced
    undiscounted too (its long-run cost rate and rates by kind)."""
    first, kinds, ranges, rule, improved = _best_cycle(
        grid, ages, failure, 0, rate
    )
    _warn_not_threshold(ranges)
    length = grid.cycle * grid.step
    found = long_run_cost(ages.part, rule, failure, length)
    rates, spent = _by_kind(names, grid.anytime, found)
    extra: Dict[str, Any] = {}
    if rate > 0.0:
        npv = discounted_cost(ages.part, rule, failure, length, rate)
        extra = {
            "discount_rate": rate,
            "npv": npv,
            "eac": rate * npv,
        }
    policy = CalendarPolicy(
        cost_rate=found.cost,
        cost_rate_se=None,
        replacement_rates=rates,
        cost_rates=spent,
        method="dp",
        basis="exact",
        step=grid.step,
        period=length,
        determined_until=None,
        threshold_only=not ranges,
        settings={
            "improved": improved,
            "cycle_steps": grid.cycle,
            "max_age": ages.size * ages.step,
        },
        life=life,
        **extra,
    )
    table = _CycleTable(
        first, kinds, found.at(grid.step, grid.cycle, repeats=True)
    )
    return policy._bind(table, names, grid, ages.size * ages.step)


def _run_in(grid, ages, failure, start, settle, span):
    """The best decisions over a window from grid index ``start``: a new
    unit run in over ``settle`` steps, then ``span`` steps, and a settling
    length for the end; as a rule to the end of the span, and whether it is
    one of thresholds."""
    n = settle + span
    first, kinds, ranges = _window(grid, start, n + settle, ages, failure)
    end = n * grid.step
    rule = _decided_rule(grid, first[:n], kinds[:n], ranges, start, end)
    return rule, ranges


def _long_run(grid, ages, failure, settle):
    """What the best decisions cost a unit of time over a cycle too long to
    sweep again and again, followed once for all of it, or for ``LIVES`` mean
    lives where that is less, and that cost's standard error; whether they are
    thresholds; and for how many steps."""
    span, start = math.ceil(LIVES * ages.mean / grid.step), settle * grid.step
    whole = grid.cycle is not None and grid.cycle <= span
    if whole:
        span = grid.cycle
    rule, ranges = _run_in(grid, ages, failure, 0, settle, span)
    end = start + span * grid.step
    found, error = over_many_lives(ages.part, rule, failure, start, end, whole)
    if not whole:
        _warn_rough(grid.calendar, end - start, found.cost, error)
    return found, error, ranges, span


def _slowest_drift(calendar) -> float:
    """The longest that two kinds of opportunity whose periods are all but in
    a ratio of small whole numbers take to drift past each other."""
    periods = [o.period for o in calendar.opportunities if o.periodic]
    slowest = 0.0
    for p, q in itertools.combinations(periods, 2):
        near = Fraction(q / p).limit_denominator(10)
        apart = abs(near.denominator * q - near.numerator * p)
        if apart > 1e-9 * max(p, q):
            slowest = max(slowest, p * q / apart)
    return slowest


def _warn_rough(calendar, span: float, cost: float, error: float) -> None:
    """Say how far a cost over ``span``, part of a long cycle, may be off,
    where that may be more than ``ROUGH`` of it."""
    drift = _slowest_drift(calendar)
    if drift > span:
        warnings.warn(
            "Two of the opportunities' periods are nearly in step: they take "
            f"{drift:,.4g} to drift past each other, and the cost is a mean "
            f"over {span:,.4g}, as they fall in it. Give periods that are in "
            "step, or method='sampling', which takes times from all of the "
            "cycle.",
            UserWarning,
            stacklevel=outside_level(),
        )
    elif 2.0 * error > ROUGH * abs(cost):
        warnings.warn(
            "The opportunities fall together again only after a very long "
            f"time, so the cost is a mean over {LIVES:,.0f} of the part's "
            f"mean lives, and may be off by about {200.0 * error / cost:.2g}% "
            f"(two standard errors: {cost:.6g}, give or take "
            f"{2.0 * error:.2g}). Periods that share a shorter cycle are "
            "worked out exactly.",
            UserWarning,
            stacklevel=outside_level(),
        )


def _differenced_policy(
    grid, ages, failure, settle, names, life
) -> CalendarPolicy:
    """A periodic calendar too long to sweep again and again, by a long
    finite horizon: the cost over a long span (``_long_run``), after a
    settling length."""
    found, error, ranges, span = _long_run(grid, ages, failure, settle)
    _warn_not_threshold(ranges)
    rates, spent = _by_kind(names, grid.anytime, found)
    policy = CalendarPolicy(
        cost_rate=found.cost,
        cost_rate_se=error or None,
        replacement_rates=rates,
        cost_rates=spent,
        method="dp",
        basis="differenced",
        step=grid.step,
        period=None,
        determined_until=None,
        threshold_only=not ranges,
        settings={
            "differenced_over": span * grid.step,
            "settle": settle * grid.step,
            "table_until": span * grid.step,
            "max_age": ages.size * ages.step,
        },
        life=life,
    )
    first, kinds, _ = _window(grid, 0, span + settle, ages, failure)
    table = _WindowTable(
        grid, ages, failure, settle, first[:span], kinds[:span]
    )
    return policy._bind(table, names, grid, ages.size * ages.step)


def _sampled_rate(grid, ages, failure, settle, samples, rng):
    """The cost rate as the mean, over uniformly sampled times of the
    cycle, of the cost over a window from each, a new unit run in before
    it, and its standard error; and each kind's rate and cost."""
    longest = max(
        [o.period for o in grid.calendar.opportunities if o.periodic]
        + [ages.mean]
    )
    span = int(math.ceil(longest / grid.step))
    cycle = grid.cycle if grid.cycle is not None else 2**62
    found = []
    for _ in range(samples):
        start = int(rng.integers(0, cycle)) - settle
        rule, _ = _run_in(grid, ages, failure, start, settle, span)
        begin = settle * grid.step
        found.append(
            over_a_window(
                ages.part, rule, failure, begin, begin + span * grid.step
            )
        )
    time = span * grid.step
    rates = np.array([window.cost for window in found]) / time
    by_kind = [
        _by_kind(grid.names, grid.anytime, window, samples * time)
        for window in found
    ]
    return (
        float(rates.mean()),
        float(rates.std(ddof=1) / math.sqrt(samples)),
        *(
            {name: sum(one[i][name] for one in by_kind) for name in total}
            for i, total in enumerate(by_kind[0])
        ),
    )


def _sampled_policy(
    grid, ages, failure, settle, samples, seed, names, life
) -> CalendarPolicy:
    rng = np.random.default_rng(checks.seed(seed))
    rate, error, rates, spent = _sampled_rate(
        grid, ages, failure, settle, samples, rng
    )
    first, kinds, ranges = _window(grid, 0, 1 + settle, ages, failure)
    policy = CalendarPolicy(
        cost_rate=rate,
        cost_rate_se=error,
        replacement_rates=rates,
        cost_rates=spent,
        method="sampling",
        basis="sampled",
        step=grid.step,
        period=None,
        determined_until=None,
        threshold_only=not ranges,
        settings={
            "mc_samples": samples,
            "settle": settle * grid.step,
            "cycle": None if grid.cycle is None else grid.cycle * grid.step,
            "max_age": ages.size * ages.step,
        },
        life=life,
    )
    table = _WindowTable(grid, ages, failure, settle, first[:1], kinds[:1])
    return policy._bind(table, names, grid, ages.size * ages.step)


def _dated_policy(
    part, calendar, anytime, ages, failure, settle, tail, names, life
) -> CalendarPolicy:
    """A calendar with given dates: the policy over the plan and a
    settling length past it, solved with the chosen tail; with the other
    tail too, for the first time the two differ. The cost rate, and each
    kind's, are the repeated plan's."""
    step = ages.step
    end = max(calendar.plan_end, 0.0)
    table = int(math.ceil(end / step)) + settle
    tables = {}
    for name in TAILS:
        grid = _Grid(calendar, anytime, step, tail=name)
        first, kinds, ranges = _window(grid, 0, table + settle, ages, failure)
        tables[name] = (grid, first[:table], kinds[:table], ranges)
    grid, first, kinds, ranges = tables[tail]
    other = tables["anytime" if tail == "repeat" else "repeat"]
    differ = _differ(first, kinds, other[1], other[2])
    until = (differ[0] if differ.size else table) * step
    repeated = tables["repeat"][0]
    if repeated.cycle is not None and repeated.cycle <= MAX_CYCLE:
        *_, rule, _ = _best_cycle(
            repeated, ages, failure, repeated.cycle_start, 0.0
        )
        basis, error = "exact", 0.0
        length = repeated.cycle * step
        found = long_run_cost(ages.part, rule, failure, length)
    else:
        found, error, _, _ = _long_run(repeated, ages, failure, settle)
        basis = "differenced"
    rates, spent = _by_kind(names, anytime, found)
    _warn_not_threshold(ranges)
    policy = CalendarPolicy(
        cost_rate=found.cost,
        cost_rate_se=error or None,
        replacement_rates=rates,
        cost_rates=spent,
        method="dp",
        basis=basis,
        step=step,
        period=None,
        determined_until=float(until),
        threshold_only=not ranges,
        settings={
            "tail": tail,
            "repeat": repeated.repeat,
            "table_until": end + step,
            "settle": settle * step,
            "max_age": ages.size * ages.step,
        },
        life=life,
    )
    window = _WindowTable(grid, ages, failure, settle, first, kinds)
    return policy._bind(window, names, grid, ages.size * ages.step)


def _warn_not_threshold(ranges) -> None:
    if ranges:
        warnings.warn(
            "At some times the ages that replace are not all those from "
            "the youngest (a life whose hazard falls): the threshold given "
            "is the youngest age that replaces, and some older ones are "
            "kept. The cost keeps them; next_replacement() and schedule() go "
            "by the threshold, and replace them. For a rule to follow as it "
            "is priced, compare one age for each opportunity, with "
            "opportunity_policy_cost().",
            stacklevel=outside_level(),
        )


def given_rule(
    calendar, anytime, ages: dict, start: float, end: float, repeat=None
) -> Rule:
    """A given rule (the age from which each kind replaces, by name; a
    kind left out never does) at the opportunities from ``start`` to
    ``end``, timed from ``start``; dates past the plan ``repeat`` every so
    long."""
    rows = [
        (t, ages.get(o.name, math.inf), math.inf, o.cost, o.name, False)
        for o in calendar.opportunities
        for t in calendar._times(o, start, end, repeat) - start
    ]
    if anytime is None:
        return Rule.of(rows)
    return Rule.of(rows, AnyDay(anytime, ages.get(ANYTIME, math.inf)))


def calendar_policy_cost(
    part,
    calendar,
    rule,
    *,
    step=None,
    max_age=None,
    tail="repeat",
    discount_rate=0.0,
    horizon=None,
) -> float:
    """The work of ``NonRepairable.opportunity_policy_cost`` (see there):
    the rule's long-run cost rate; with ``discount_rate``, its equivalent
    cost a unit of time over the discounted long run (a periodic
    calendar of a short cycle: discounted value iteration with the
    decisions fixed); with ``horizon``, its net present cost to then (the
    plain total at rate 0)."""
    from repyability.maintenance._horizon import (
        model_horizon_rule_cost,
        ready_model_text,
    )
    from repyability.maintenance._options import (
        discount_rate as _discount_rate,
    )

    rate = _discount_rate(discount_rate)
    if not isinstance(calendar, Calendar):
        raise TypeError(f"calendar must be a Calendar; got {calendar!r}.")
    checks.one_of("tail", tail, TAILS)
    if not isinstance(rule, dict):
        raise TypeError(
            "rule must be a dict of the age from which each kind of "
            f"replacement replaces the part; got {rule!r}."
        )
    names = [o.name for o in calendar.opportunities] + [ANYTIME]
    for name, age in rule.items():
        if name not in names:
            raise ValueError(
                f"Unknown kind {name!r} in the rule: the calendar's are "
                f"{names}."
            )
        if not (checks.is_number(age) and 0.0 <= float(age)):
            raise ValueError(
                f"The age for {name!r} must be a number, at least 0 (inf "
                f"for never); got {age!r}."
            )
    rule = {k: float(v) for k, v in rule.items() if float(v) < math.inf}
    failure, anytime = calendar._prices(part)
    if ANYTIME in rule and anytime is None:
        raise ValueError(
            "The rule replaces on any day, which the calendar does not "
            "allow (its anytime is None)."
        )
    step = _resolve_step(step, calendar, part)
    if horizon is not None:
        return model_horizon_rule_cost(
            part,
            calendar,
            anytime,
            failure,
            rule,
            _horizon_time(horizon),
            rate,
        )
    repeat = calendar._repeat()
    start = calendar.plan_start or 0.0
    cycle, count = calendar._cycle(repeat)
    whole = count <= MAX_CYCLE and cycle <= MAX_CYCLE * _mean(
        part, _survival(part)
    )
    if rate > 0.0 and not (calendar.periodic and whole):
        what = (
            f"The calendar repeats only after {cycle:,.6g} in its time"
            if calendar.periodic
            else "A calendar of given dates does not repeat"
        )
        ready = ready_model_text(rate, _span(part), end=calendar.plan_end)
        raise NotImplementedError(
            f"{what}, so a rule's discounted long run is not priced "
            f"exactly. Give {ready}: the rule's net present cost to "
            "then; or leave discount_rate at 0."
        )
    if whole:
        priced = given_rule(
            calendar, anytime, rule, start, start + cycle, repeat
        )
        if rate > 0.0:
            npv = discounted_cost(part, priced, failure, cycle, rate)
            return rate * npv
        return long_run_cost(part, priced, failure, cycle).cost
    settle = SETTLE_SPANS * _span(part)
    span = LIVES * _mean(part, _survival(part))
    end = settle + min(cycle, span)
    priced = given_rule(calendar, anytime, rule, start, start + end, repeat)
    whole = cycle <= span
    found, error = over_many_lives(part, priced, failure, settle, end, whole)
    if not whole:
        _warn_rough(calendar, span, found.cost, error)
    return found.cost
