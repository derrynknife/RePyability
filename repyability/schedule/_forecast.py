"""Failures, events and shuts on the calendar, through the map between
dates and model time.

RePyability's models answer in model time; this module asks them from
dates and labels their answers with dates. It adds no probability: each
function turns calendar dates into model time (operating time through a
``UsageForecast``, or calendar time since a start), calls an existing
method, and puts the dates back.

- ``failures_by_period``: a ``NonRepairable`` part's expected failures,
  cost and their range in each calendar period
  (``NonRepairable.failures``, ``cost_by_window``,
  ``cost_distribution``), run to failure, on a replacement policy, or
  with what a task does to it on its dates (``_on_dates``): inspect it
  for a warning, replace it, or service it.
- ``events_by_period``: a ``RepairableRBD``'s expected events (and,
  on request, cost) in each calendar period
  (``RepairableRBD.expected_events_by_window``, ``cost_by_window``), or,
  where it has no exact ones, its simulations'.
- ``shutdown_spec``: shuts on a ``Recurrence`` as a ``RepairableRBD``
  shutdown at given times.
- ``Opportunity.from_recurrence`` (``opportunity_times`` here): dated
  shuts laid on a part's model time, for ``Opportunities``.
"""

from __future__ import annotations

import math
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from repyability.utils.checks import is_number
from repyability.utils.checks import seed as checks_seed
from repyability.utils.checks import whole_number
from repyability.utils.own_models import owns_models
from repyability.utils.vectors import just_after, just_before
from repyability.utils.wrappers import outside_level

from . import _discount
from ._beyond import replaced_at_once
from ._does import Inspects, Replaces
from ._meters import UNITS, Clock, clock, time_unit, use_unit
from ._on_dates import Renewed, dead_first, on_dates
from ._recurrence import Recurrence, _period
from ._service import Serviced, Services, serviced
from ._task import Task
from ._usage import UsageForecast, _Plain

#: The range every forecast here gives: the 5th and 95th percentiles, a
#: 90% two-sided range.
RANGE_LEVELS = (5.0, 95.0)
RANGE_WORDS = "the 5th to 95th percentile (90% of outcomes, two-sided)"

#: How close a part's present value is worked out by default: the
#: quadrature's error estimate, as a share of it.
NPV_TOLERANCE = 1e-3

#: How many runs a part's present values' ranges are simulated from, by
#: default.
NPV_RUNS = 10_000
_YEAR_SECONDS = 3600.0 * _discount.HOURS_A_YEAR


# ------------------------------------------------------------ helpers


def _model_label(model: Any) -> Optional[str]:
    """The unit label a model carries (surpyval's ``model.unit``, or a
    diagram's ``unit``), or None."""
    label = getattr(model, "unit", None)
    return label if isinstance(label, str) else None


def _resolve_unit(
    unit: Optional[str],
    label: Optional[str],
    what: str,
    notes: List[str],
    use: bool = False,
) -> str:
    """The model-time unit to use: ``unit`` if given, else the one the
    model's label names, else hours (with a note). With ``use``, a unit
    of use (``"km"``, ``"cycles"``, a meter of the plan's own) is taken
    too, given or labelled, to be read from the duty plan's meter of it
    (``UsageForecast.reading``)."""
    if use:
        return _resolve_use(unit, label, what, notes)
    if unit is not None:
        if unit not in UNITS:
            raise ValueError(
                f"unit must be one of {', '.join(map(repr, UNITS))}; got "
                f"{unit!r}."
            )
        named = time_unit(label)
        if named is not None and named != unit:
            raise ValueError(
                f"unit={unit!r}, but the {what} is labelled {label!r}: give "
                "the unit the life was fitted in."
            )
        return unit
    if label is None:
        notes.append(
            f"The {what} names no unit: its times are taken as hours "
            "(give unit= otherwise)."
        )
        return "hours"
    named = time_unit(label)
    if named is None:
        raise ValueError(
            f"The {what} is labelled {label!r}, which is not a unit of "
            f"time: give unit=, one of {', '.join(map(repr, UNITS))}, for "
            "how its times are read from dates."
        )
    return named


def _resolve_use(
    unit: Optional[str], label: Optional[str], what: str, notes: List[str]
) -> str:
    """``_resolve_unit`` with units of use: a unit of time as there, any
    other text the unit of use it names (``"kilometres"`` is ``"km"``)."""
    given = unit if unit is not None else label
    if not isinstance(given, str) or not given.strip():
        if unit is not None:
            raise ValueError(f"unit must name a unit; got {unit!r}.")
        return _resolve_unit(None, None, what, notes)
    named = time_unit(given)
    if named is None:
        named = use_unit(given) or " ".join(given.split())
    if unit is not None and label is not None:
        theirs = time_unit(label) or use_unit(label) or label
        if theirs != named:
            raise ValueError(
                f"unit={unit!r}, but the {what} is labelled {label!r}: give "
                "the unit the life was fitted in."
            )
    return named


def _usage(usage) -> UsageForecast:
    if not isinstance(usage, UsageForecast):
        raise TypeError(
            "usage must be a UsageForecast (DutyPlan(...).forecast(...), "
            "or UsageForecast.calendar(start, end) for calendar time); got "
            f"{usage!r}."
        )
    return usage


def _period_edges(usage: UsageForecast, period: str, year_start=1):
    """The forecast's periods: their starts and ends (the site's
    wall-clock times) and the real seconds from the forecast's start to
    each end."""
    found = usage.by_period(period, year_start=year_start)
    origin = usage._clock.instant(usage.start, "start")
    seconds = np.array(
        [
            (usage._clock.instant(t, "end") - origin).total_seconds()
            for t in found.ends
        ]
    )
    return found, seconds


def _tolerance(value) -> float:
    if not (is_number(value) and 0.0 < float(value) < 1.0):
        raise ValueError(
            "npv_tolerance must be a share of the present value, more "
            f"than 0 and less than 1 (such as 1e-4); got {value!r}."
        )
    return float(value)


def _worth_error(discount: float, seconds: float, error, on_the_way):
    """How far a present value can be out where the expected cost it
    discounts can be out by ``error`` in all, ``seconds`` from the start,
    and by ``on_the_way`` at any time before: it weighs what accrues by
    the discount when it falls, from 1 to ``left`` at the end, so by so
    much of the first and the rest of the second."""
    left = float(_discount.factor(discount, seconds / _YEAR_SECONDS))
    return left * error + abs(1.0 - left) * on_the_way


#: The most a present value may be out, as a share of itself, unsaid.
ROUGH = 1e-3


def warn_rough(
    what: str, value: float, error: float, asked: float, where: str
) -> None:
    """Say so where ``value`` may be out by more than ``ROUGH`` of itself,
    or than was ``asked``; ``where`` is the field that has its error."""
    if error > max(ROUGH, asked) * abs(value):
        share = f" ({error / abs(value):.2g} of itself)" if value else ""
        warnings.warn(
            f"{what}, {value:.6g}, may be out by {error:.3g}{share}: see "
            f"{where}.",
            stacklevel=outside_level(),
        )


def _policy_costs(
    part, plan, age: float, planned: np.ndarray, ends: np.ndarray
) -> Tuple[
    Callable[[np.ndarray, np.ndarray], np.ndarray], float, ContextManager
]:
    """What a part of ``age``, on a policy's ``plan``, is expected to cost in
    each stretch of its time that ends at given times, where the clock has
    stood or not (``_window_cost.Due``), but for those dead on arrival at the
    start; and how far that by one of ``ends`` may be out. ``planned`` are the
    plan's ``planned_times``. The costs' means alone, and not their
    distributions (``cost_by_window``), as a present value asks for them over
    hundreds of stretches at once; and within what they are asked for, so
    that a curve they are read from is worked out once."""
    from repyability import NodeState
    from repyability.maintenance import AgePolicy, UnitPlan
    from repyability.maintenance._window_cost import AGE, CALENDAR, Due
    from repyability.maintenance._window_outcomes import window_costs

    if plan.policy == CALENDAR:

        def by_rule(times: np.ndarray, stood: np.ndarray) -> np.ndarray:
            return window_costs(
                part,
                np.append(0.0, times),
                age=age,
                calendar=plan.calendar,
                stood=np.append(False, stood),
                levels=RANGE_LEVELS,
            ).mean

        return by_rule, 0.0, nullcontext()

    renewed = Renewed(part, age, planned)
    # (Each brings those put in dead before one that works.)
    each = part.cp + part.cu * renewed.dead
    if plan.policy != AGE:

        def costs(times: np.ndarray, stood: np.ndarray) -> np.ndarray:
            due = Due.of(plan._replace(stood=stood), times)
            made = np.diff(due.before, prepend=0)
            return part.cu * renewed.in_each(due.edges) + each * made

        error = part.cu * renewed.error(float(ends[-1]))
        return costs, error, nullcontext()
    # (Its diagram's curve, at all the times at once.)
    unit = UnitPlan(
        part.reliability,
        "instant",
        (AgePolicy(plan.every, cost=part.cp),),
    ).diagram()
    state = {"unit": NodeState(age=age)} if age else None

    def of_unit(times: np.ndarray, stood: np.ndarray) -> np.ndarray:
        due = Due.of(plan._replace(stood=stood), times)
        by = unit.expected_events(due.edges, state=state)
        failed, made = by.node_failures["unit"], by.node_preventive["unit"]
        cost = part.cu * failed + part.cp * made
        # A diagram's windows leave out what is due as they end.
        last = np.append(0.0, due.times)[due.before]
        then = (due.before > 0) & (last == due.edges)
        cost[then] += each * renewed.lasted(due.edges[then])
        return np.diff(cost, prepend=0.0)

    return of_unit, 0.0, unit._sharing_curves()


def _failed_by(part, plan, age: float, ends: np.ndarray) -> np.ndarray:
    """The chance that a part replaced at an age, or on fixed times, fails at
    least once by each of ``ends``: until it does, its replacements fall on
    dates known from the start, whichever it is."""
    from repyability.maintenance._window_cost import Due

    due = Due.of(plan, ends)
    ends = _in_time(due.edges, due.stood)
    return Renewed(part, age, due.times).failed_by(ends, due.before)


def _in_time(ends: np.ndarray, stood: np.ndarray) -> np.ndarray:
    """The operating times ``ends`` by which what falls at one is in the
    period that ends there where the clock has ``stood`` at it, and else in
    the next."""
    return np.where(stood, ends, just_before(ends))


def _as_they_cost(
    own: np.ndarray,
    accrued: np.ndarray,
    present: np.ndarray,
    seconds: np.ndarray,
    discount: float,
) -> np.ndarray:
    """Each period's present value, of what it costs of its ``own``: what has
    ``accrued`` in it by a curve of the running total, and what that is worth
    at ``present``, say no more than when in the period it falls. A period
    that costs next to nothing after dear ones keeps its digits so."""
    ends = np.append(0.0, seconds) / _YEAR_SECONDS
    then = _discount.factor(discount, ends)
    with np.errstate(divide="ignore", invalid="ignore"):
        worth = present / accrued
    worth = np.where(np.isfinite(worth), worth, 0.5 * (then[:-1] + then[1:]))
    least, most = np.sort([then[:-1], then[1:]], axis=0)
    return own * np.clip(worth, least, most)


def _accrued_npv(
    usage: UsageForecast,
    seconds: np.ndarray,
    unit: str,
    discount: float,
    tolerance: float,
    costs: Callable[[np.ndarray, np.ndarray], np.ndarray],
    notes: List[str],
    cost_error: float = 0.0,
    jumps: np.ndarray = np.array([]),
    bends: np.ndarray = np.array([]),
):
    """The present value, in each period and in all, of a part's expected
    cost, which accrues as it runs: ``(by period, total, precision)``.

    ``costs(ends, stood)`` is the expected cost in each of the consecutive
    windows of operating time ending at ``ends`` (in order, from 0), what
    falls at an end included where the clock has ``stood`` at it
    (``_window_cost.Due``). So ``C(s)``, the expected cost by the calendar
    time ``s``, is their sum to the operating time the duty plan has run by
    ``s``, where it may stand since before ``s``; it may jump at the operating
    times ``jumps`` (it stands nowhere that matters where there are none),
    and the rate it rises at change at ``bends``. Its present value is the
    diagram's (``_common._discounted_accrual``), each cost discounted from when
    it is expected to fall, each period's to within ``tolerance`` of itself.
    The precision is how far that may be out in all, plus what ``cost_error``
    (a bound on how far ``C`` itself may be from the true expected cost,
    anywhere in the forecast) can move the value (``_worth_error``).
    """
    from repyability.rbd._common import _DISCOUNT_ROUNDS, _discounted_accrual

    from ._usage import crossings

    meter, scale = usage.reading(unit)
    rate = _discount.continuous(discount)
    ends = np.asarray(seconds, float) / _YEAR_SECONDS

    def run(years: np.ndarray) -> np.ndarray:
        """The operating time by ``years`` from the start and, as its
        imaginary part, whether the clock has stood there (1), which is
        later than the moment it got to it (0)."""
        # (To the microsecond, a moment's own: the years round it.)
        t = usage._start_s + np.round(years * _YEAR_SECONDS, 6)
        model = np.maximum(usage._since_start(meter, t) / scale, 0.0)
        return model + 1j * (_stood(usage, meter, t) & (jumps.size > 0))

    edges = np.append(0.0, ends)

    def accrued(years: np.ndarray, period: np.ndarray) -> np.ndarray:
        """What has accrued by ``years`` from the start since the ``period``
        each is in began, as one row: the sum of its own stretches' costs.
        (Every period's edges are among the times each time, so that what is
        worked out on a grid up to the last of them is on one grid.)"""
        knots, where = np.unique(
            run(np.append(edges, years)), return_inverse=True
        )
        where = np.ravel(where)
        begins, at = where[: edges.size], where[edges.size :]
        cost, moving = np.zeros(knots.size), knots != 0.0
        if moving.any():
            by = knots[moving]
            cost[moving] = costs(by.real, by.imag > 0.0)
        out = np.zeros(at.size)
        for k in np.unique(period):
            its = period == k
            # (What is due just as the forecast starts is the first's.)
            first, last = begins[k] if k else -1, begins[k + 1]
            since = np.append(0.0, np.cumsum(cost[first + 1 : last + 1]))
            # (A time as good as an edge's may read past it on the meter.)
            out[its] = since[np.clip(at[its], first, last) - first]
        return out[None, :]

    knots, values = usage._map(meter)
    base = float(usage._at_s(meter, usage._start_s, left=True))

    def when(ran: np.ndarray) -> np.ndarray:
        """The years from the start by which it has first run so long."""
        at = crossings(knots, values[0], base + ran * scale) - usage._start_s
        return np.unique(at[np.isfinite(at)]) / _YEAR_SECONDS

    present, precision = _discounted_accrual(
        None, ends, rate, tolerance, when(jumps), when(bends), accrued
    )
    by_period = present[0]
    total = float(by_period.sum())
    precision += _worth_error(
        discount, float(seconds[-1]), cost_error, cost_error
    )
    if precision > tolerance * abs(total):
        notes.append(
            f"The present value is within {precision:.3g} of the true one "
            f"({precision / total:.2g} of it), short of npv_tolerance="
            f"{tolerance:g}: {_DISCOUNT_ROUNDS} rounds of halving is the "
            "most worked out."
        )
    return by_period, total, precision


def _stood(usage: UsageForecast, meter: str, t: np.ndarray) -> np.ndarray:
    """Whether ``meter`` has stood since the forecast's start or since before
    each time ``t`` (seconds), so that what fell due at its reading is done:
    nothing is, as the forecast starts."""
    return usage._stood(meter, t) & (t > usage._start_s)


def _instants(days, clock_: Clock, at) -> List[datetime]:
    """Each date at the clock time ``at`` (midnight by default), as a real
    instant at the site."""
    when = clock("00:00" if at is None else at, "at")
    return [clock_.wall(datetime.combine(day, when)) for day in days]


# ------------------------------------------------------- a part by period


@dataclass(frozen=True)
class FailuresByPeriod(_Plain):
    """A part's failures and their cost in each calendar period: returned
    by ``failures_by_period``.

    Each period's numbers are its own (not a running total) and add up
    over the periods to the whole forecast's (the ranges do not add:
    ``total`` has the whole forecast's own).

    Attributes
    ----------
    period : str
        ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``.
    starts, ends : tuple of datetime
        Each period's start and end at the site (the first starts at the
        forecast's start, the last ends at its end).
    unit : str
        The model's unit of time.
    operating : numpy.ndarray
        The operating time in each period, in ``unit``.
    model_ends : numpy.ndarray
        The operating time from the forecast's start to each period's
        end: the model-time windows the part was asked about.
    age : float
        The part's age at the forecast's start, in ``unit``.
    policy : str
        ``"run to failure"``, ``"age replacement"``, ``"block
        replacement"`` (a part a ``task`` replaces, too), ``"calendar"``,
        ``"on condition"`` (a part a ``task`` inspects for a warning) or
        ``"serviced"`` (a unit a ``task`` services).
    method : str
        ``"exact"`` (``NonRepairable.failures``, or a serviced unit
        repaired in place) or ``"numerical"`` (``cost_by_window``, to its
        ``precision``).
    expected_failures : numpy.ndarray
        The expected failures in each period.
    probability : numpy.ndarray
        The chance of at least one failure from the forecast's start to
        each period's end.
    probability_in_period : numpy.ndarray or None
        The chance of at least one failure in each period.
    expected_planned : numpy.ndarray or None
        The expected planned replacements in each period (None when run
        to failure or serviced): with a ``task``, its own or the changes on
        a warning, each in the period the task is dated in.
    expected_cost : numpy.ndarray or None
        The expected cost in each period, as it falls (not discounted,
        with a discount too: the present values are ``expected_npv``);
        None for a part with no cost.
    cost_low, cost_high : numpy.ndarray or None
        Each period's cost range: its 5th and 95th percentiles (90% of
        outcomes, two-sided).
    failures_low, failures_high : numpy.ndarray or None
        The same for the number of failures.
    planned_low, planned_high : numpy.ndarray or None
        The same for the number of planned replacements (None when run to
        failure or serviced).
    replacements_low, replacements_high : numpy.ndarray or None
        The same for the number of replacements in all, failures and
        planned ones together: the parts each period takes (not the sum of
        the other two's, which vary together). None for a unit repaired in
        place, which takes none.
    total : dict
        The whole forecast's: ``expected_failures``, ``probability`` (of
        at least one failure), ``expected_cost`` and, with ranges,
        ``cost_low``, ``cost_high``, ``failures_low``, ``failures_high``,
        ``replacements_low``, ``replacements_high``,
        ``failure_probabilities`` (of 0, 1, 2, ... failures) and
        ``replacement_probabilities``; with planned replacements,
        ``expected_planned``, ``planned_low``, ``planned_high`` and
        ``planned_probabilities``. With
        ``for_ever``: ``npv_beyond`` (past the forecast, discounted to its
        start), ``npv_for_ever``, ``npv_precision_for_ever`` and
        ``eac_for_ever``.
    range : str
        What the ranges are, in words.
    notes : tuple of str
        What the forecast assumed.
    discount : float or None
        The yearly discount rate given; None when none was.
    expected_npv : numpy.ndarray or None
        With a discount: what each period's expected cost is worth at the
        forecast's start, the cost discounted from when it is expected to
        fall inside the period (``total`` then has ``"expected_npv"`` and
        ``"npv_precision"`` too). ``cost_low`` and ``cost_high`` are not
        discounted; ``npv_low`` and ``npv_high`` are.
    npv : float or None
        The periods' ``expected_npv`` summed: the forecast's expected
        cost as a present value.
    npv_precision : float or None
        How far the true ``npv`` can be from the one given: the error
        estimate of the integral its expected cost is discounted by (0
        at a discount of 0).
    eac : float or None
        The equivalent annual cost: the steady cost a year over the
        forecast worth ``npv``.
    npv_low, npv_high : numpy.ndarray or None
        With a discount: each period's cost as a present
        value, its 5th and 95th percentiles (``total`` then has
        ``"npv_low"`` and ``"npv_high"``, the whole forecast's), from
        ``mc_samples`` simulated runs of the part, each cost discounted
        from the moment it falls.
    seed : int or None
        The seed those runs were drawn from (to repeat them).
    """

    period: str
    starts: Tuple[datetime, ...]
    ends: Tuple[datetime, ...]
    unit: str
    operating: np.ndarray
    model_ends: np.ndarray
    age: float
    policy: str
    method: str
    expected_failures: np.ndarray
    probability: np.ndarray
    probability_in_period: Optional[np.ndarray]
    expected_planned: Optional[np.ndarray]
    expected_cost: Optional[np.ndarray]
    cost_low: Optional[np.ndarray]
    cost_high: Optional[np.ndarray]
    failures_low: Optional[np.ndarray]
    failures_high: Optional[np.ndarray]
    planned_low: Optional[np.ndarray]
    planned_high: Optional[np.ndarray]
    replacements_low: Optional[np.ndarray]
    replacements_high: Optional[np.ndarray]
    total: Dict[str, Any]
    range: str
    notes: Tuple[str, ...]
    discount: Optional[float] = None
    expected_npv: Optional[np.ndarray] = None
    npv: Optional[float] = None
    npv_precision: Optional[float] = None
    eac: Optional[float] = None
    npv_low: Optional[np.ndarray] = None
    npv_high: Optional[np.ndarray] = None
    seed: Optional[int] = None

    def __repr__(self) -> str:
        cost = (
            ""
            if self.total.get("expected_cost") is None
            else f", expected cost {self.total['expected_cost']:.4g}"
        )
        return (
            f"FailuresByPeriod({len(self.starts)} {self.period}s from "
            f"{self.starts[0]:%Y-%m-%d}: expected failures "
            f"{self.total['expected_failures']:.4g}, chance of at least "
            f"one {self.total['probability']:.3g}{cost})"
        )


def _percentile(values, probabilities, q: float) -> float:
    """The least value not exceeded with a chance of at least ``q``%."""
    cumulative = np.cumsum(probabilities)
    k = int(np.searchsorted(cumulative, q / 100.0 - 1e-12))
    return float(values[min(k, len(values) - 1)])


def _some(chances) -> float:
    """The chance of one or more, from that of each number: a small one is
    the sum of its own, not what is left of nearly 1."""
    return float(np.sum(chances[1:]))


def _count_chances(window) -> Dict[str, np.ndarray]:
    """The chance of each number, from 0, of a window's (a
    ``CostDistribution``'s) failures, of its planned replacements, and of
    the two together."""
    from repyability.maintenance._window_cost import replacement_chances

    return {
        "failures": window.failure_probabilities,
        "planned": window.planned_probabilities,
        "replacements": replacement_chances(window.probabilities),
    }


def _count_ranges(chances: Dict[str, np.ndarray]) -> Dict[str, float]:
    """The ranges of the numbers whose ``_count_chances`` are given."""
    return {
        f"{name}_{end}": _percentile(np.arange(len(P)), P, level)
        for name, P in chances.items()
        for end, level in zip(("low", "high"), RANGE_LEVELS)
    }


#: What a task can do to a part whose failures are forecast, in words: what
#: the part then is, and what the task does to it.
_KINDS = {
    Inspects: ("An inspected part", "inspects"),
    Replaces: ("A replaced part", "replaces"),
    Services: ("A serviced unit", "services"),
}


def _on_task(part, task, notes) -> Union[Inspects, Replaces, Serviced, None]:
    """What ``task`` does to the part, where a task is given (``part`` then
    the ``Inspects``, ``Replaces`` or ``Services`` that says so); None for a
    part on its own."""
    kind = next((k for k in _KINDS if isinstance(part, k)), None)
    if kind is None:
        if task is not None:
            raise TypeError(
                "task= is the task that inspects, replaces or services the "
                "part: give the part as what the task does to it, "
                "Inspects(part, pf_interval=...), Replaces(part) or "
                f"Services(plan, effect); got {part!r}."
            )
        return None
    if not isinstance(task, Task):
        what, does = _KINDS[kind]
        raise TypeError(
            f"{what} needs the task that {does} it, for the dates: give "
            f"task=, a Task; got {task!r}."
        )
    return serviced(part, notes) if isinstance(part, Services) else part


@owns_models
def failures_by_period(
    part,
    usage,
    period: str = "month",
    *,
    task: Optional[Task] = None,
    age: float = 0.0,
    unit: Optional[str] = None,
    every: Optional[float] = None,
    resets: Optional[bool] = None,
    since_renewal: Optional[float] = None,
    calendar=None,
    discount: Optional[float] = None,
    escalation: Optional[float] = None,
    npv_tolerance: float = NPV_TOLERANCE,
    mc_samples: Optional[int] = None,
    seed: Optional[int] = None,
    year_start=1,
    for_ever: bool = False,
) -> FailuresByPeriod:
    """A part's expected failures, their cost and its range in each
    calendar period, through the map between dates and operating time.

    Each period's end is turned into operating time since the forecast's
    start (``usage.model_time``), the part is asked about those windows
    with its existing methods, and the answers come back labelled with the
    periods' dates. Each period's expected failures, cost and range, under
    any policy (``every``, ``calendar``), are
    [`NonRepairable.cost_by_window`][repyability.NonRepairable.cost_by_window]'s
    (numerical); run to failure, the chance of at least one failure by
    each period's end is
    [`NonRepairable.failures`][repyability.NonRepairable.failures]'s
    (exact). A part ``cost_by_window`` does not take (no
    ``unplanned_cost``, or a replacement that takes time) is run to
    failure with ``failures``' exact expected failures and no ranges, the
    reason in the notes. Ranges are the 5th to 95th percentile: 90% of
    outcomes, two-sided.

    With a ``task``, the part is what the task does to it on its dates
    (numerical), and each planned replacement is in the period of its
    date. ``Inspects(part, pf_interval=...)``: it is replaced when an
    inspection finds its warning, and when it fails, so its planned
    replacements are the changes on a warning. ``Replaces(part)``: a new
    one is put in each time the task is done, whatever its age, and when
    it fails (which does not move the task's dates). ``Services(plan,
    effect)``: the unit is not replaced, and each service takes away what
    the effect says of its age, or, with a
    [`HazardRatio`][repyability.schedule.HazardRatio], keeps the unit on
    its life, failing so many times as often while a service is overdue; a
    failure puts in a new one, or is repaired in place, as the plan has it.

    Parameters
    ----------
    part : NonRepairable, Inspects, Replaces or Services
        The part, its life in operating time (hours by default), or in a
        unit of use (km, cycles, starts) its duty plan has a meter of; or,
        with ``task``, what the task does to it:
        [`Inspects`][repyability.schedule.Inspects], with its P-F interval
        and the chance an inspection finds a warning,
        [`Replaces`][repyability.schedule.Replaces] or
        [`Services`][repyability.schedule.Services], with the unit's
        ``UnitPlan`` and what a service does to it.
    usage : UsageForecast
        The map between dates and operating hours, and the plan's other
        meters
        ([`DutyPlan.forecast`][repyability.schedule.DutyPlan.forecast]); its
        start is the part's "now". ``UsageForecast.calendar`` for a life in
        calendar time.
    period : str, optional
        ``"day"``, ``"week"``, ``"month"`` (the default), ``"quarter"`` or
        ``"year"``, at the site.
    task : Task, optional
        With an ``Inspects``, a ``Replaces`` or a ``Services``: the task
        that inspects, replaces or services the part, for its dates. An
        inspection's or a service's own cost is not in the part's costs
        ([`work_by_period`][repyability.schedule.work_by_period] adds it
        up); a replacement's is, the task's ``cost`` or the part's
        ``planned_cost`` (one price: given both, they must agree), and
        ``work_by_period`` adds up the same money.
    age : float, optional
        The part's age at the forecast's start, in ``unit``; by default 0:
        put in as the forecast starts, when it fails if it is dead on
        arrival, whether or not the plant runs then.
        A serviced unit's is its virtual age, less than what it has run
        where the services so far took some of that away.
    unit : str, optional
        The unit the part's life is in (``"hours"``, ``"days"``, ...; or a
        unit of use, ``"km"``, ``"miles"``, ``"cycles"``, ``"starts"`` or
        any meter of the plan's, read from that meter, see
        [`UsageForecast.reading`][repyability.schedule.UsageForecast.reading]);
        by default the one its model's label names, else hours (with a
        note). A unit of one kind converts (a life in miles on a plan in
        km); one of another kind is refused (a life in km on a plan of
        hours alone).
    every, resets, since_renewal, calendar : optional
        A replacement policy, as
        [`NonRepairable.cost_by_window`][repyability.NonRepairable.cost_by_window]
        takes it, in ``unit``; by default run to failure. A ``calendar``
        is the policy of
        [`optimal_opportunity_policy`][repyability.NonRepairable.optimal_opportunity_policy],
        for stops in model time, whose times count from the forecast's
        start, or on real dates, worked out from the forecast's day and
        plan (its part's age is then the policy's where ``age`` is 0)
        ([`Opportunity.from_recurrence`][repyability.Opportunity.from_recurrence]
        lays dated shuts there).
    discount : float, optional
        A yearly discount rate (0.07 for 7% a year): the result then has
        each period's ``expected_npv``, the expected cost as a present
        value at the forecast's start, with ``npv``, ``npv_precision``
        and ``eac``. An expected cost accrues as the part runs, and each
        part of it is discounted from when it is expected to fall: an
        integral over the forecast, whose error estimate is
        ``npv_precision``. The present values' 5th and 95th percentiles
        too (``npv_low``, ``npv_high``), simulated; the costs' ranges
        stay undiscounted. By default None: no present
        values.
    escalation : float, optional
        With ``discount``, the effective yearly rate every cost
        escalates at from its price today (0.03 for 3% a year): the
        present values (and ``eac``) take each cost grown to when it
        falls, at the net yearly rate ``(1 + discount) / (1 + escalation)
        - 1``. By default None: today's prices.
    npv_tolerance : float, optional
        How close the present values are worked out: the integral's pieces
        are cut in two until each period's value, and so ``npv``, is within
        this share of itself (the notes say when ``npv_precision`` falls
        short of it); by default 1e-3, ten cents in a hundred dollars.
    mc_samples : int, optional
        With a discount: the runs of the part the present values' ranges
        (``npv_low``, ``npv_high``) are simulated from; by default
        10,000. The expected values stay exact.
    seed : int, optional
        Seeds those runs; by default one is drawn, and kept in the
        result.
    year_start : int or str, optional
        The month a year starts in, 1 to 12 or a name: ``7`` (or
        ``"July"``) for a financial year from 1 July, whose quarters then
        start in July, October, January and April. By default 1, the
        calendar year.
        A financial year is named by the year it ends in (July 2026 to June
        2027 is 2027), and its quarters belong to that year.
    for_ever : bool, optional
        With a discount, run to failure: the part's value for ever too,
        the dated window then the discounted long run past it where the
        duty keeps a steady pace (``total`` then has ``"npv_beyond"``,
        ``"npv_for_ever"``, its ``"npv_precision_for_ever"`` and
        ``"eac_for_ever"``): the long run worked out from the window's
        expected failures, each discounted from when the plan's own runs
        bring it, its precision the window's and the sums' error estimates.
        It warns if a plan whose cycles do not come round together may
        move it by more than 0.1%. By default False.

    Returns
    -------
    FailuresByPeriod

    Examples
    --------
    A pump's wear ring (Weibull, scale 9,000 operating hours, shape 2.5),
    5,200 h old, on a pump running Monday to Friday 06:00 to 22:00, at
    $4,800 a failure:

    >>> import surpyval as surv
    >>> from repyability import NonRepairable
    >>> from repyability.schedule import DutyPlan, Shifts, failures_by_period
    >>> ring = NonRepairable(
    ...     surv.Weibull.from_params([9000.0, 2.5]), unplanned_cost=4800.0
    ... )
    >>> usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
    ...     "2026-11-16", "2027-12-01", readings={"hours": 12_340}
    ... )
    >>> months = failures_by_period(ring, usage, "month", age=5200.0)
    >>> round(float(months.expected_failures.sum()), 3)
    0.622
    >>> round(float(months.probability[-1]), 3)
    0.596
    >>> round(months.total["expected_cost"])
    2988

    The same pump's fan bearing fails at random, 1 in 10,000 hours, and a
    round on the first Monday of each month finds the rise in vibration
    that comes 240 hours before, 8 times in 10; then it is changed. The
    bearings the round and the failures take over the year, with their
    range:

    >>> from repyability.schedule import Inspects, Recurrence, Task
    >>> bearing = NonRepairable(
    ...     surv.Exponential.from_params([1e-4]),
    ...     planned_cost=2000.0, unplanned_cost=12000.0,
    ... )
    >>> months = failures_by_period(
    ...     Inspects(bearing, pf_interval=240.0, detection_probability=0.8),
    ...     usage,
    ...     task=Task(
    ...         "vibration round",
    ...         every=Recurrence.monthly(weekday="Mon", nth=1),
    ...     ),
    ... )
    >>> total = months.total
    >>> round(total["expected_planned"], 3)
    0.228
    >>> round(total["expected_failures"], 3)
    0.21
    >>> total["replacements_low"], total["replacements_high"]
    (0.0, 2.0)

    A 6-monthly service fits a new wear ring, at $600. The failures left in
    between, quarter by quarter, and the year's cost, with its range:

    >>> from repyability.schedule import Replaces
    >>> quarters = failures_by_period(
    ...     Replaces(ring),
    ...     usage,
    ...     "quarter",
    ...     age=5200.0,
    ...     task=Task(
    ...         "new wear ring",
    ...         every=Recurrence.every(6, "months", "2026-12-01"),
    ...         cost=600.0,
    ...     ),
    ... )
    >>> [round(float(n), 3) for n in quarters.expected_failures]
    [0.022, 0.009, 0.016, 0.009, 0.016]
    >>> total = quarters.total
    >>> round(total["expected_cost"], 2)
    1550.82
    >>> total["cost_low"], total["cost_high"]
    (1200.0, 6000.0)

    A service that replaces nothing takes 40% off the age of the pump's
    gearbox, which is repaired in place, at $12,000, when it fails. The
    failures it leaves over the year, and with no service:

    >>> from repyability.maintenance import (
    ...     ImperfectRepair, Prices, Restoration, UnitPlan
    ... )
    >>> from repyability.schedule import Services
    >>> gearbox = UnitPlan(
    ...     surv.Weibull.from_params([8760.0, 3.0]),
    ...     "instant",
    ...     prices=Prices(repair=12000.0),
    ...     imperfect_repair=ImperfectRepair(q=1.0),
    ... )
    >>> service = Task(
    ...     "service", every=Recurrence.every(3, "months", "2026-12-01")
    ... )
    >>> for effect in (Restoration(q=0.6), None):
    ...     total = failures_by_period(
    ...         Services(gearbox, effect), usage, task=service, age=4000.0
    ...     ).total
    ...     print(round(total["expected_failures"], 3), total["failures_high"])
    0.142 1.0
    0.771 2.0
    """
    usage = _usage(usage)
    notes: List[str] = []
    does = _on_task(part, task, notes)
    if does is not None:
        part = does.part
    unit = _resolve_unit(
        unit,
        _model_label(getattr(part, "reliability", None)),
        "life",
        notes,
        use=True,
    )
    meter, _ = usage.reading(unit)
    if not (is_number(age) and 0.0 <= float(age) < np.inf):
        raise ValueError(f"age must be a number, at least 0; got {age!r}.")
    age = float(age)
    discount = _discount.yearly(discount)
    given, discount = discount, _discount.net(discount, escalation)
    npv_tolerance = _tolerance(npv_tolerance)
    runs = (
        NPV_RUNS
        if mc_samples is None
        else whole_number(mc_samples, "mc_samples")
    )
    seed = checks_seed(seed)
    used_seed = None
    for_ever = _for_ever_checked(
        for_ever, discount, every, calendar, part, does
    )
    found, seconds = _period_edges(usage, period, year_start)
    ends = np.atleast_1d(usage.model_time(list(found.ends), unit=unit))
    ends = np.maximum.accumulate(np.maximum(ends, 0.0))
    operating = np.diff(ends, prepend=0.0)
    n = len(ends)
    from repyability.maintenance._site_policy import on_a_forecast
    from repyability.maintenance._window_cost import (
        _check_part,
        _plan,
        counted,
        planned_times,
    )
    from repyability.maintenance._window_outcomes import window_costs

    # What the policy has due in operating time (with a task there is none,
    # and a policy given with one is refused below).
    timed = None
    if does is None and (every is not None or calendar is not None):
        _check_part(part)
        calendar, age = on_a_forecast(calendar, usage, seconds, ends, age)
        timed = _plan(part, every, resets, age, since_renewal, calendar)

    # What falls due as the clock stops is done then, in the period it stops
    # in; as one ends with the clock running, it is the next's.
    stood = _stood(usage, meter, usage._start_s + seconds)
    if does is not None:
        stood[:] = False  # (the task's dates say which each of its is in)
    # A period with no operating time (a week the plant is shut) has nothing
    # in it, but for what falls due as it starts.
    then = stood & ~np.append(False, stood[:-1])
    runs_in = (operating > 0.0) | then
    asked = runs_in.copy()
    total_end = float(ends[-1]) if n else 0.0
    expected = np.zeros(n)
    planned = cost = low = high = in_period = dated = None
    ranges: Dict[str, np.ndarray] = {}
    total: Dict[str, Any] = {}
    has_cost = getattr(part, "cu", None) is not None
    windows = None
    in_place = isinstance(does, Serviced) and does.in_place
    # A new part dead on arrival fails as the forecast starts, whenever the
    # plant first runs; ``working`` is the age of one known to work then.
    dead, working = 0.0, age
    if age == 0.0 and getattr(part, "reliability", None) is not None:
        dead = dead_first(part)
        working = np.nextafter(0.0, 1.0) if dead else age
    if dead and n:
        asked[0] = True
    if does is not None:
        dated = on_dates(
            does, task, usage, unit, age, ends, seconds, discount, notes
        )
        # Every period: the task may be done in one of no operating time.
        asked[:] = True
        windows = window_costs(
            part,
            np.r_[0.0, ends],
            every,
            resets=resets,
            age=age,
            since_renewal=since_renewal,
            calendar=calendar,
            at=dated,
            levels=RANGE_LEVELS,
        )
        notes.append(
            "The chance of each number of failures is exact: they come at "
            "random, at the hazard of the unit's age."
            if in_place
            else "The chance of each number of failures"
            + (
                " and of changes on a warning"
                if isinstance(does, Inspects)
                else ""
            )
            + " is worked out on a grid, to within "
            f"{windows.precision:.2g}."
        )
    elif total_end > 0.0 or (timed is not None and runs_in.any()):
        try:
            windows = window_costs(
                part,
                np.r_[0.0, ends[asked]],
                every,
                resets=resets,
                age=age,
                since_renewal=since_renewal,
                calendar=calendar,
                stood=np.r_[False, stood[asked]],
                levels=RANGE_LEVELS,
            )
        except (ValueError, NotImplementedError) as error:
            if timed is not None:
                raise
            # Run to failure needs no cost_by_window: the expected values
            # are NonRepairable.failures', with no ranges.
            notes.append(
                f"No cost or ranges by period: {error} The expected "
                "failures are NonRepairable.failures' (exact; a "
                "replacement taking time runs no hours, and the dates "
                "take it as taking no calendar time)."
            )
    if windows is not None:
        policy = windows.policy
        method = "exact" if in_place else "numerical"
        # No planned replacements to count.
        unplanned = policy in ("run to failure", "serviced")
        whole = windows.total
        chances = _count_chances(whole)
        ranges = {key: np.zeros(n) for key in _count_ranges(chances)}
        planned, cost = np.zeros(n), np.zeros(n)
        low, high = np.zeros(n), np.zeros(n)
        in_period = np.zeros(n)
        for k, w in zip(np.flatnonzero(asked), windows.windows):
            expected[k] = w.expected_failures
            planned[k] = w.expected_planned
            cost[k] = w.mean
            low[k], high[k] = (float(c) for c in w.percentiles)
            for key, value in _count_ranges(_count_chances(w)).items():
                ranges[key][k] = value
            in_period[k] = _some(w.failure_probabilities)
        total = {
            "expected_failures": float(whole.expected_failures),
            "expected_planned": float(whole.expected_planned),
            "expected_cost": float(whole.mean),
            "cost_low": float(whole.percentiles[0]),
            "cost_high": float(whole.percentiles[1]),
            **_count_ranges(chances),
            "failure_probabilities": chances["failures"].tolist(),
            "planned_probabilities": chances["planned"].tolist(),
            "replacement_probabilities": chances["replacements"].tolist(),
        }
        if unplanned:
            # (Nor, where the unit is repaired in place, any others.)
            planned = None
            for numbers in (ranges, total):
                for key in list(numbers):
                    if "planned" in key or (in_place and "replacement" in key):
                        del numbers[key]
    else:
        policy, method, unplanned = "run to failure", "exact", True
    if policy == "run to failure":
        by = np.append(_in_time(ends, stood), total_end)
        if age == 0.0:
            # A new part dead on arrival fails as the forecast starts,
            # whenever the plant first runs.
            by = np.maximum(by, np.nextafter(0.0, 1.0))
        forecast = part.failures(by, age=age)
        cumulative = np.asarray(forecast.expected_failures, float)
        probability = np.asarray(forecast.probability, float)[:n]
        if method == "exact":
            expected = np.diff(cumulative[:n], prepend=0.0)
            if has_cost:
                cost = expected * part.cu
            total = {
                "expected_failures": float(cumulative[-1]),
                "expected_cost": (
                    None if not has_cost else float(cumulative[-1] * part.cu)
                ),
            }
        total["probability"] = float(probability[-1]) if n else 0.0
    elif dated is not None:
        probability = dated.failed_by(part, age, ends)
        total["probability"] = float(probability[-1])
    else:
        # The chance of a failure by each period's end, under the policy:
        # cost_distribution over each span from the start.
        assert timed is not None
        if math.isfinite(timed.every):
            probability = _failed_by(
                part, timed._replace(stood=stood), age, ends
            )
        else:
            probability = np.zeros(n)
            for i in range(n):
                ((by_then,),) = counted(
                    part,
                    [timed._replace(stood=np.array([False, stood[i]]))],
                    np.array([0.0, ends[i]]),
                    False,
                )
                probability[i] = _some(by_then.P.sum(axis=1))
        total["probability"] = float(probability[-1]) if n else 0.0
    if meter == "hours":
        notes.append(
            "Operating time comes from the duty plan "
            f"({usage.describe()}); the part's age is at the forecast's "
            "start."
        )
    else:
        notes.append(
            f"The life is counted in {unit}, read from the duty plan's "
            f"{meter!r} meter ({usage.describe()}); the part's age is at "
            "the forecast's start, in "
            f"{unit}."
        )
    if low is not None:
        notes.append(f"Ranges are {RANGE_WORDS}.")
    expected_npv = npv = npv_precision = eac = None
    npv_low = npv_high = None
    if discount is not None and cost is None:
        notes.append(
            "No present value: the part has no cost (give " "unplanned_cost=)."
        )
    elif discount is not None:
        if discount == 0.0:
            expected_npv = np.array(cost, float)
            npv, npv_precision = float(total["expected_cost"] or 0.0), 0.0
        else:
            # Run to failure, a window's expected cost is its expected
            # failures' (failures' exact counts, which cost_by_window's
            # distributions only repeat, at many times the work).
            cost_error, jumps = 0.0, np.array([])
            one_curve: ContextManager = nullcontext()
            costs: Callable[[np.ndarray, np.ndarray], np.ndarray]
            if dated is not None:
                # The failures accrue as the part runs; the task's
                # replacements are at its dates, added below.
                with_task = dated.expected(part, age, total_end)

                def costs(ends: np.ndarray, _) -> np.ndarray:
                    return part.cu * with_task.in_each(ends)

            elif timed is not None:
                jumps = planned_times(timed, total_end, bool(stood[-1]))
                costs, cost_error, one_curve = _policy_costs(
                    part, timed, working, jumps, ends
                )

            else:
                alone = Renewed(part, age, np.array([]))

                def costs(ends: np.ndarray, _) -> np.ndarray:
                    return part.cu * alone.in_each(ends)

                # The counts are linear between their grid's points: how
                # far that can be from the true count is in the precision.
                cost_error = part.cu * part._failures_error(total_end, age)

            at_start = (
                dead if dated is None else dated.dead_at_start(part, age)
            )
            with one_curve:
                expected_npv, npv, npv_precision = _accrued_npv(
                    usage,
                    seconds,
                    unit,
                    discount,
                    npv_tolerance,
                    costs,
                    notes,
                    cost_error,
                    jumps,
                    np.array([]) if dated is None else dated._bends(),
                )
                if timed is not None:
                    own = np.array(cost, float)
                    own[0] -= part.cu * at_start
                    accrues = np.zeros(n)
                    accrues[runs_in] = costs(ends[runs_in], stood[runs_in])
                    expected_npv = _as_they_cost(
                        own, accrues, expected_npv, seconds, discount
                    )
                    npv = float(expected_npv.sum())
            expected_npv[0] += part.cu * at_start
            npv += part.cu * at_start
            if dated is not None:
                assert windows is not None
                price = windows.total.planned_cost or 0.0
                # (Each brings those put in dead before one that works.)
                each = price + part.cu * dead_first(part)
                changes = each * with_task.found * dated.worth
                expected_npv += np.bincount(
                    dated.periods, weights=changes, minlength=n
                )
                npv += float(changes.sum())
                npv_precision += _worth_error(
                    discount,
                    float(seconds[-1]),
                    *with_task.cost_errors(part.cu, price),
                )
        eac = _discount.equivalent_annual(
            npv, discount, float(seconds[-1]) / _YEAR_SECONDS
        )
        total["expected_npv"] = npv
        total["npv_precision"] = npv_precision
        warn_rough(
            "The forecast's present value",
            npv,
            npv_precision,
            npv_tolerance,
            "npv_precision",
        )
        notes.append(
            f"{_discount.words(given, usage.start, escalation)} The "
            "present values (expected_npv, npv) discount the expected "
            "cost from when it is expected to fall, to within "
            f"{npv_precision:.3g} in all; expected_cost"
            + (" and cost_low, cost_high are" if low is not None else " is")
            + " not discounted."
        )
        if low is not None:
            assert windows is not None
            from repyability.rbd._npv_runs import _seed

            seed = used_seed = _seed(seed)

            worth, counts = _discounted_runs(
                part,
                (
                    timed or _plan(part, None, None, age, None, at=dated)
                )._replace(stood=np.r_[False, stood[asked]]),
                usage,
                meter,
                unit,
                np.r_[0.0, ends[asked]],
                _window_starts(usage, found, asked),
                discount,
                runs,
                seed,
            )
            npv_low, npv_high = np.zeros(n), np.zeros(n)
            for i, (k, w) in enumerate(
                zip(np.flatnonzero(asked), windows.windows)
            ):
                npv_low[k], npv_high[k] = _stratified(
                    worth[i],
                    counts[i],
                    w.failure_probabilities,
                    unplanned,
                    notes,
                    f"in the period from {found.starts[k]}",
                )
            total["npv_low"], total["npv_high"] = _stratified(
                worth.sum(axis=0),
                counts.sum(axis=0),
                windows.total.failure_probabilities,
                unplanned,
                notes,
                "over the forecast",
            )
            notes.append(
                "npv_low and npv_high are the present values' ranges, "
                f"{RANGE_WORDS}, simulated: {runs:,} runs of the part (seed "
                f"{seed}), each cost discounted from the moment it falls "
                "(when the meter reaches its operating time, as for "
                "expected_npv"
                + (
                    ""
                    if unplanned
                    else (
                        "; a change on a warning, at its inspection"
                        if isinstance(does, Inspects)
                        else "; a replacement by the task, when it is done"
                    )
                )
                + "), the runs with each number of failures weighted by its "
                "exact chance."
            )
        else:
            notes.append(
                "No ranges of the present values: there are no ranges of "
                "the costs to discount (see the notes above)."
            )
    if used_seed is None and (mc_samples is not None or seed is not None):
        notes.append(
            "mc_samples= and seed= were not used: they are for the present "
            "values' ranges, which need a discount= and the costs' ranges."
        )
    if for_ever:
        _for_ever(
            part,
            usage,
            meter,
            unit,
            age,
            total_end,
            discount,
            policy,
            npv,
            npv_precision,
            total,
            notes,
        )
    return FailuresByPeriod(
        period=period,
        starts=found.starts,
        ends=found.ends,
        unit=unit,
        operating=operating,
        model_ends=ends,
        age=age,
        policy=policy,
        method=method,
        expected_failures=expected,
        probability=probability,
        probability_in_period=in_period,
        expected_planned=planned,
        expected_cost=cost,
        cost_low=low,
        cost_high=high,
        failures_low=ranges.get("failures_low"),
        failures_high=ranges.get("failures_high"),
        planned_low=ranges.get("planned_low"),
        planned_high=ranges.get("planned_high"),
        replacements_low=ranges.get("replacements_low"),
        replacements_high=ranges.get("replacements_high"),
        total=total,
        range=RANGE_WORDS,
        notes=tuple(notes),
        discount=given,
        expected_npv=expected_npv,
        npv=npv,
        npv_precision=npv_precision,
        eac=eac,
        npv_low=npv_low,
        npv_high=npv_high,
        seed=used_seed,
    )


def _discounted_runs(
    part, plan, usage, meter, unit, edges, starts, discount, runs, seed
) -> Tuple[np.ndarray, np.ndarray]:
    """``runs`` seeded histories of ``part`` under ``plan`` (``cost_by_
    window``'s simulation, ``_window_cost._simulate``) over the windows
    of operating time between ``edges``: each window's cost as a present
    value and its number of failures (arrays of windows by runs), each
    failure's or planned replacement's cost discounted at the yearly rate
    ``discount`` from the moment the meter reaches its operating time, as
    ``expected_npv`` discounts an expected cost (``_accrued_npv``);
    ``starts`` is each window's start, seconds on the forecast's clock."""
    from repyability.maintenance._window_cost import _simulate

    from ._usage import crossings

    knots, values = usage._map(meter)
    _, scale = usage.reading(unit)
    base = float(usage._at_s(meter, usage._start_s, left=True))
    rate = _discount.continuous(discount) / _YEAR_SECONDS  # per second

    def factor(y: np.ndarray, window: np.ndarray) -> np.ndarray:
        # (Rounding may put one past the last reading.)
        y = np.minimum(y, edges[-1])
        at = crossings(knots, values[0], base + y * scale)
        # One at an operating time that its window starts with falls once
        # that has started, and one due at once at the start.
        at = np.maximum(at, starts[window])
        return np.exp(-rate * (at - usage._start_s))

    found = _simulate(part, plan, edges, runs, seed, factor)
    return found[-1], found[0]


def _window_starts(usage, found, moving) -> np.ndarray:
    """The seconds from the forecast's origin to the start of each period
    with operating time."""
    clock_ = usage._clock
    return np.array(
        [
            (clock_.instant(t, "start") - usage._origin).total_seconds()
            for t, keep in zip(found.starts, moving)
            if keep
        ]
    )


def _stratified(worth, counts, chances, unplanned: bool, notes, where: str):
    """The 5th and 95th percentiles of a present value from simulated
    runs (``worth``, with each run's number of failures ``counts``), each
    run weighted by the exact chance of its number of failures shared
    among the runs with that number. With no planned replacements
    (``unplanned``), no failure is worth exactly 0, with or without runs; a
    number of failures with a chance but no runs is left out, and the notes
    say how much it held."""
    chances = np.asarray(chances, float)
    n = chances.size
    known = counts < n
    found = np.bincount(counts[known], minlength=n)
    each = np.where(found > 0, chances / np.maximum(found, 1), 0.0)
    weight = np.where(known, each[np.minimum(counts, n - 1)], 0.0)
    values = worth
    if unplanned:
        # No failure is worth 0: its exact chance, runs or not.
        weight = np.where(counts == 0, 0.0, weight)
        values = np.r_[0.0, worth]
        weight = np.r_[chances[0], weight]
        found[0] = 1
    missing = float(chances[found == 0].sum())
    if missing > 1e-3:
        notes.append(
            f"The runs had no history with some numbers of failures "
            f"{where}, whose chance ({missing:.3g}) the present values' "
            "ranges leave out: give more mc_samples."
        )
    order = np.argsort(values, kind="stable")
    weight = weight[order] / weight.sum()
    return (
        _percentile(values[order], weight, RANGE_LEVELS[0]),
        _percentile(values[order], weight, RANGE_LEVELS[1]),
    )


def _for_ever_checked(for_ever, discount, every, calendar, part, does) -> bool:
    """``for_ever``, refused before any work where it cannot be had."""
    if not isinstance(for_ever, bool):
        raise TypeError(f"for_ever must be True or False; got {for_ever!r}.")
    if not for_ever:
        return False
    if isinstance(does, (Inspects, Serviced)):
        what = (
            "Inspects(...)" if isinstance(does, Inspects) else "Services(...)"
        )
        raise NotImplementedError(
            "for_ever=True values the part run to failure here; "
            f"task_value(task, {what}, usage, for_ever=True) values it with "
            "the task on its dates, and without it."
        )
    if does is not None:
        raise ValueError(
            "for_ever=True values the part run to failure here; "
            "task_value(task, Replaces(part), usage, discount=, "
            "for_ever=True) values it replaced on the task's dates."
        )
    if discount is None or not discount > 0.0:
        raise ValueError(
            "for_ever=True needs a discount above 0 (net of any escalation): "
            "otherwise a part's costs for ever add up without end."
        )
    if every is not None or calendar is not None:
        raise ValueError(
            "for_ever=True values the part run to failure; a replacement "
            "policy for ever is valued by the dated replacement policies "
            "(repyability.maintenance), not here."
        )
    if getattr(part, "cu", None) is None:
        raise ValueError(
            "for_ever=True needs the part's cost: give unplanned_cost=."
        )
    replaced_at_once(part)
    return True


def _for_ever(
    part,
    usage,
    meter,
    unit,
    age,
    end,
    discount,
    policy,
    npv,
    precision,
    total,
    notes,
) -> None:
    """The part's value for ever: the window's ``npv`` and the discounted
    long run past it (``_beyond``), into ``total``."""
    from . import _beyond

    assert npv is not None and discount is not None
    _, scale = usage.reading(unit)
    duty = _beyond.steady_duty(usage, meter, scale)
    per_second = _discount.continuous(discount) / _YEAR_SECONDS
    tail, error = _beyond.run_to_failure_beyond(
        part, age, end, per_second / duty.pace, duty
    )
    seconds = usage._end_s - usage._start_s
    at_end = math.exp(-per_second * seconds)
    beyond = at_end * tail
    total["npv_beyond"] = beyond
    total["npv_for_ever"] = npv + beyond
    total["npv_precision_for_ever"] = precision + at_end * error
    warn_rough(
        "The present value for ever",
        npv + beyond,
        precision + at_end * error,
        0.0,
        "npv_precision_for_ever",
    )
    total["eac_for_ever"] = _discount.continuous(discount) * (npv + beyond)
    per_year = duty.pace * _YEAR_SECONDS
    notes.append(
        f"For ever: past the forecast's end ({usage.end}) the duty keeps "
        f"its pace, {per_year:,.4g} {unit} a year, each failure discounted "
        "from when the plan's own runs bring it; run to failure from the "
        "part as the window leaves it, discounted to the forecast's start."
    )


# ------------------------------------------------------ a system by period


@dataclass(frozen=True)
class EventsByPeriod(_Plain):
    """A system's expected events (and, on request, cost) in each calendar
    period: returned by ``events_by_period``.

    Attributes
    ----------
    period : str
    starts, ends : tuple of datetime
        Each period's start and end at the site.
    unit : str
        The diagram's unit of time.
    model_ends : numpy.ndarray
        Each period's end on the diagram's clock: real (calendar) time
        since the forecast's start, in ``unit``.
    events : EventsByWindow
        [`RepairableRBD.expected_events_by_window`][repyability.RepairableRBD.expected_events_by_window]'s
        answer over those windows (exact; where it refuses the diagram,
        the means of the simulations' histories, as a note says):
        failures, repairs, replacements, tests, outages and downtime, by
        period.
    cost : CostByWindow or None
        [`RepairableRBD.cost_by_window`][repyability.RepairableRBD.cost_by_window]'s
        answer, with ``cost=True``: each period's mean (exact where the
        events are), and its range (5th to 95th percentile) simulated.
        Both are the costs as they fall, not discounted, with a discount
        too: the present values are ``expected_npv`` and ``present``.
    range : str or None
        What the ranges are, in words (None with no cost).
    notes : tuple of str
    discount : float or None
        The yearly discount rate given; None when none was.
    expected_npv : numpy.ndarray or None
        With a discount: what each period's expected cost is worth at the
        forecast's start, each cost discounted from when it falls
        ([`expected_cost`][repyability.RepairableRBD.expected_cost] with
        its ``discount_rate``, exact, or in the simulations, whose costs
        the mean then is).
    npv : float or None
        The periods' ``expected_npv`` summed.
    eac : float or None
        The equivalent annual cost: the steady cost a year over the
        forecast worth ``npv``.
    npv_low, npv_high : numpy.ndarray or None
        With a discount: each period's cost as a present value, its 5th
        and 95th percentiles, simulated: in the runs behind ``cost``, each
        cost discounted from the moment it falls. None, with a note that
        says why, where the runs cannot be priced so.
    present : CostByWindow or None
        Those runs' present values, laid out as ``cost`` is: ``mean`` is
        ``expected_npv``, and ``total_percentile(95)`` the whole
        forecast's 95th percentile (the periods' own do not add up to
        it). Its ``percentile_error`` and ``total_percentile_error`` say
        how sure they are.
    """

    period: str
    starts: Tuple[datetime, ...]
    ends: Tuple[datetime, ...]
    unit: str
    model_ends: np.ndarray
    events: Any
    cost: Any
    range: Optional[str]
    notes: Tuple[str, ...]
    discount: Optional[float] = None
    expected_npv: Optional[np.ndarray] = None
    npv: Optional[float] = None
    eac: Optional[float] = None
    npv_low: Optional[np.ndarray] = None
    npv_high: Optional[np.ndarray] = None
    present: Any = None

    def __repr__(self) -> str:
        return (
            f"EventsByPeriod({len(self.starts)} {self.period}s from "
            f"{self.starts[0]:%Y-%m-%d}: expected system failures "
            f"{float(np.sum(self.events.system_failures)):.4g})"
        )


def events_by_period(
    rbd,
    usage,
    period: str = "month",
    *,
    state=None,
    unit: Optional[str] = None,
    cost: bool = False,
    mc_samples: Optional[int] = None,
    seed: Optional[int] = None,
    discount: Optional[float] = None,
    escalation: Optional[float] = None,
    year_start=1,
) -> EventsByPeriod:
    """A ``RepairableRBD``'s expected events, and on request its cost, in
    each calendar period.

    A diagram's clock is calendar time (its blocks' ``"duty"`` and
    ``"basis"`` put running hours on it), so each period's end is the real
    time from the forecast's start to it, in the diagram's unit; the
    diagram is asked about those windows
    ([`expected_events_by_window`][repyability.RepairableRBD.expected_events_by_window],
    exact) and the answers come back labelled with the periods' dates.
    Events the exact methods refuse (a service that restores a unit only
    partly, repair crews with other lives than exponential, ...) are
    counted in the simulations' histories instead, as a note says. With
    ``cost=True``,
    [`cost_by_window`][repyability.RepairableRBD.cost_by_window] adds
    each period's cost: its mean, exact where the events are, and its range
    (the 5th to 95th percentile, 90% of outcomes, two-sided), simulated.

    Parameters
    ----------
    rbd : RepairableRBD
    usage : UsageForecast or CalendarContext
        Gives the periods, the site's time zone and "now" (its start);
        ``UsageForecast.calendar(start, end)`` when there is no plan.
        A [`CalendarContext`][repyability.schedule.CalendarContext] also
        gives each unit its duty plan (and its unit of time, and the dates
        of tasks on a recurrence rule): a plan of one share is worked out
        exactly, as a block's ``"duty"``. With a plan that changes over
        time (weekday shifts), a unit whose repairs and tasks take no time
        (a task counted in operating time) is its operating-time process
        seen through the plan, exact too, and one whose repairs take time
        and that has no task or tests is worked out from new; otherwise
        each unit's life is drawn in operating time and put on the
        calendar by its plan, so the events are the means of the
        simulations' histories (every task and test counted, those in zero
        time too, and a shut's starts exact), and the cost's means
        simulated too.
    period : str, optional
        ``"day"``, ``"week"``, ``"month"`` (the default), ``"quarter"`` or
        ``"year"``.
    state : dict or str, optional
        Where the components are at the forecast's start, as for
        [`expected_events`][repyability.RepairableRBD.expected_events].
    unit : str, optional
        The diagram's unit of time; by default the one its models' labels
        name, else hours (with a note).
    cost : bool, optional
        Also the cost by period (simulated range), by default False.
    mc_samples, seed : optional
        The simulations, where there are any: with ``cost=True``, as for
        ``cost_by_window`` (10,000 by default), and for events with no
        exact value (1,000 by default).
    discount : float, optional
        With ``cost=True``, a yearly discount rate (0.07 for 7% a year):
        the result then has each period's ``expected_npv``, its expected
        cost as a present value at the forecast's start, with ``npv`` and
        ``eac``. Exact where the mean cost is: the diagram's clock is
        calendar time, so the yearly rate is one continuous rate per unit
        of it, ``ln(1 + discount)`` over the units in a year of 365.25
        days, which
        [`expected_cost`][repyability.RepairableRBD.expected_cost] takes
        as its ``discount_rate``; the simulations' costs are discounted
        from when each falls. The range of each period's present value
        (``npv_low``, ``npv_high``), and of the whole forecast's
        (``present``), is simulated. By default None: no present values.
    escalation : float, optional
        With ``discount``, the effective yearly rate every cost
        escalates at from its price today (0.03 for 3% a year): the
        present values (and ``eac``) take each cost grown to when it
        falls, at the net yearly rate ``(1 + discount) / (1 + escalation)
        - 1``. By default None: today's prices.
    year_start : int or str, optional
        The month a year starts in, 1 to 12 or a name: ``7`` (or
        ``"July"``) for a financial year from 1 July, whose quarters then
        start in July, October, January and April. By default 1, the
        calendar year.
        A financial year is named by the year it ends in (July 2026 to June
        2027 is 2027), and its quarters belong to that year.

    Returns
    -------
    EventsByPeriod

    Examples
    --------
    A pump whose failures come at a constant rate (one per 2,000 hours on
    average), repaired at once, by month in 2027:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> from repyability.schedule import UsageForecast, events_by_period
    >>> rbd = RepairableRBD(
    ...     [("s", "pump"), ("pump", "t")],
    ...     {"pump": {
    ...         "reliability": surv.Exponential.from_params([1 / 2000.0]),
    ...         "repairability": "instant",
    ...     }},
    ... )
    >>> usage = UsageForecast.calendar("2027-01-01", "2028-01-01")
    >>> months = events_by_period(rbd, usage, unit="hours")
    >>> [round(float(x), 3) for x in months.events.system_failures[:2]]
    [0.372, 0.336]
    """
    from ._calendar import calendar_of

    context = calendar_of(usage)
    if context is not None:
        if unit is not None and unit != context.unit:
            raise ValueError(
                f"unit={unit!r} differs from the calendar's unit "
                f"({context.unit!r}): give it once, on the calendar."
            )
        rbd = context.diagram(rbd)
        usage, unit = context.usage, context.unit
    usage = _usage(usage)
    notes: List[str] = []
    discount = _discount.yearly(discount)
    given, discount = discount, _discount.net(discount, escalation)
    if discount is not None and not cost:
        raise ValueError(
            "discount= gives the cost as a present value: ask for the "
            "cost too, with cost=True."
        )
    unit = _resolve_unit(unit, _model_label(rbd), "diagram", notes)
    found, seconds = _period_edges(usage, period, year_start)
    ends = seconds / 3600.0 / UNITS[unit]
    from repyability.rbd._clock_renewal import on_clock
    from repyability.rbd._curves import slow_over_time
    from repyability.rbd._streams import shared_seed

    events = None
    if not slow_over_time(rbd):  # (else it is simulated: see there)
        try:
            events = rbd.expected_events_by_window(ends, state=state)
        except NotImplementedError:
            pass
    simulated = events is None
    if simulated or cost:
        # The histories, the costs and the present values are cut from
        # one set of simulations, seeded once.
        seed = shared_seed(seed)
    if events is None:
        events = _history_events(rbd, ends, state, mc_samples, seed)
        notes.append(
            (
                "A unit's duty plan changes over time, so its life on the "
                "calendar depends on when each unit is put into service"
                if on_clock(rbd)
                else "expected_events refuses the diagram, and says why"
            )
            + ": the events are counted in the simulations' histories (means "
            f"of {_runs_of(rbd, mc_samples)} runs), not exact."
        )
    costs = None
    if cost:
        costs = rbd.cost_by_window(
            ends,
            state=state,
            mc_samples=mc_samples,
            seed=seed,
            levels=RANGE_LEVELS,
        )
        notes.append(
            f"Each period's mean cost is simulated, and its range "
            f"({RANGE_WORDS})."
            if simulated
            else f"Each period's mean cost is exact; its range "
            f"({RANGE_WORDS}) is simulated."
        )
    expected_npv = npv = eac = npv_low = npv_high = present = None
    if discount is not None:
        from repyability.rbd import _window_report

        rate = _discount.per_unit(discount, UNITS[unit])
        unspread = _unspread(rbd)
        runs = None
        if simulated or unspread is None:
            runs = _present_by_run(rbd, ends, rate, state, mc_samples, seed)
        if simulated:
            assert runs is not None
            expected_npv = runs.mean(axis=1)
        else:
            expected_npv = _expected_present(rbd, ends, rate, state)
        npv = float(np.sum(expected_npv))
        if unspread is not None:
            notes.append(f"No range of the present values: {unspread}")
        else:
            assert runs is not None
            present = _window_report.of_runs(
                ends, runs, expected_npv, RANGE_LEVELS
            )
            npv_low, npv_high = present.percentiles.T
        eac = _discount.equivalent_annual(
            npv, discount, float(seconds[-1]) / _YEAR_SECONDS
        )
        notes.append(
            f"{_discount.words(given, usage.start, escalation)} The "
            "present values (expected_npv, npv) discount each cost from "
            "when it falls ("
            + ("in each simulation" if simulated else "exact")
            + "); cost (its mean and range) is not discounted, and an "
            "acquisition cost is not in the periods."
        )
        if present is not None:
            notes.append(
                f"npv_low and npv_high ({RANGE_WORDS}) are simulated: in "
                "the runs behind the cost's range, each cost discounted "
                "from when it falls. present has the runs, for the whole "
                "forecast's range."
            )
    notes.append(
        "The diagram's clock is calendar time from the forecast's start; "
        "running hours reach it through each block's duty plan."
    )
    uses = {} if context is None else context.use
    for node, use in uses.items():
        assert context is not None
        meter, _ = context.duty[node].reading(use)
        notes.append(
            f"The life of node {node!r} is counted in {use}, read from its "
            f"duty plan's {meter!r} meter: its duty is that use's rate per "
            f"{unit[:-1] if unit.endswith('s') else unit} of the clock."
        )
    return EventsByPeriod(
        period=period,
        starts=found.starts,
        ends=found.ends,
        unit=unit,
        model_ends=ends,
        events=events,
        cost=costs,
        range=None if costs is None else RANGE_WORDS,
        notes=tuple(notes),
        discount=given,
        expected_npv=expected_npv,
        npv=npv,
        eac=eac,
        npv_low=npv_low,
        npv_high=npv_high,
        present=present,
    )


def _runs_of(rbd, mc_samples) -> int:
    """The simulations a run of ``rbd`` takes for ``mc_samples``."""
    return int(mc_samples) if mc_samples is not None else 1000


def _history_events(rbd, ends, state, mc_samples, seed):
    """Each window's expected events (an ``EventsByWindow``), the means
    over the simulations' histories: each component's events as the loop
    counts them (failures, corrective actions, tasks and tests, those in
    zero time and a hidden failure's finding included), each change of
    the system's (a failure, or planned), and each outage's time in a
    window its downtime there; a shut's starts are planned, so exact."""
    from repyability.rbd import _events, _shutdowns, _timeline_runs
    from repyability.rbd.results import EventsByWindow

    ends = np.asarray(ends, dtype=float)
    runs, counted = _timeline_runs.simulate(
        rbd,
        float(ends[-1]),
        mc_samples if mc_samples is not None else 1000,
        seed,
        None,
        None,
        False,
        "auto",
        None,
        0,
        state,
        counted=True,
    )
    starts = np.concatenate(([0.0], ends[:-1]))

    def binned(times) -> np.ndarray:
        window = np.searchsorted(ends, just_after(times), side="right")
        return np.bincount(window[window < ends.size], minlength=ends.size)

    def tally(lines):
        out = {k: np.zeros(ends.size) for k in ("f", "p", "d", "pd")}
        n = len(lines)
        for i in range(n):
            line = lines[i]
            times, planned = line.changes, line.planned
            down = np.arange(0 if line.up else 1, times.size, 2)
            at = times[down]
            out["f"] += binned(at[~planned[down]])
            out["p"] += binned(at[planned[down]])
            # Outages: from each change down to the next change up.
            begin = list(at)
            finish = [
                times[j + 1] if j + 1 < times.size else line.end for j in down
            ]
            flags = list(planned[down])
            if not line.up:
                begin.insert(0, 0.0)
                finish.insert(0, times[0] if times.size else line.end)
                flags.insert(0, False)
            for a, b, flag in zip(begin, finish, flags):
                span = np.clip(
                    np.minimum(b, ends) - np.maximum(a, starts), 0.0, None
                )
                out["d"] += span
                if flag:
                    out["pd"] += span
        return {k: v / n for k, v in out.items()}

    n = runs.n_simulations

    def per_node(bit: int) -> dict:
        return {
            node: binned(events.times[(events.kinds & bit) != 0]) / n
            for node, events in counted.items()
        }

    system = tally(runs.system)
    nodes = {node: tally(lines) for node, lines in runs.components.items()}
    shuts = np.diff(
        _shutdowns.started_before(rbd, ends).astype(float), prepend=0.0
    )
    return EventsByWindow(
        starts=starts,
        ends=ends,
        system_failures=system["f"],
        system_planned_outages=system["p"],
        system_downtime=system["d"],
        node_failures=per_node(_events.TALLY_FAILURE),
        node_corrective=per_node(_events.TALLY_CORRECTIVE),
        node_preventive=per_node(_events.TALLY_PREVENTIVE),
        node_inspections=per_node(_events.TALLY_TEST),
        node_downtime={n: v["d"] for n, v in nodes.items()},
        shutdowns=shuts,
        system_planned_downtime=system["pd"],
        system_unplanned_downtime=system["d"] - system["pd"],
        node_planned_downtime={n: v["pd"] for n, v in nodes.items()},
        node_unplanned_downtime={
            n: v["d"] - v["pd"] for n, v in nodes.items()
        },
    )


def _expected_present(rbd, ends, rate, state) -> np.ndarray:
    """Each period's expected cost as a present value, exact."""
    if rate >= 0.0:
        running = rbd.expected_cost(ends, state=state, discount_rate=rate).mean
    else:
        # Costs escalating faster than the discount: a rate below 0, valid
        # over the forecast's window.
        from repyability.rbd import _windows

        running = _windows._discounted_cost(
            rbd, ends, rate, None, None, "p", state, None
        ).mean
    running = np.atleast_1d(np.asarray(running, dtype=float))
    return np.diff(running, prepend=0.0)


def _unspread(rbd) -> Optional[str]:
    """Why the runs' present values are not the spread of the diagram's, or
    None if they are."""
    from repyability.rbd import _nested_costs, _npv_runs

    refused = _npv_runs.refusal(rbd, events=True)
    if refused is not None:
        return refused[0]
    drawn = _npv_runs.priced_at_mean(rbd)
    if drawn:
        return (
            f"component {drawn[0]!r} has a cost drawn from a distribution, "
            "which the runs price at its mean: their spread would leave out "
            "the cost's own."
        )
    for node, nested in _nested_costs.priced(rbd):
        why = _unspread(nested)
        if why is not None:
            return f"in the nested RBD at node {node!r}, {why}"
    return None


def _present_by_run(rbd, ends, rate, state, mc_samples, seed) -> np.ndarray:
    """What each simulated run costs in each period (periods by runs) as a
    present value, each cost discounted from when it falls (the histories
    ``npv_distribution`` prices, by seed). The costs are those
    ``expected_cost`` has: what values a unit over its whole life (its
    purchase, its salvage, an escalation or a retirement of its own) is no
    period's."""
    from repyability.rbd import _npv, _npv_runs, _runs

    _npv_runs._require_priceable(rbd, events=True)
    # As many runs as the costs beside them are the means of.
    n = _runs.cost_samples(mc_samples)
    money = _npv.Money.net(rbd, rate)
    each = np.zeros((ends.size, n))
    for first in range(0, n, _npv_runs._CHUNK):
        size = min(_npv_runs._CHUNK, n - first)
        ledger, _ = _npv_runs.priced_chunk(
            rbd,
            float(ends[-1]),
            ends,
            money,
            size,
            seed,
            "auto",
            first,
            state,
            run=n,
            events=True,
        )
        for (k, category, _), (present, _) in ledger.cells.items():
            if category != "salvage":
                each[k, first : first + size] += present
    return each


# ---------------------------------------------------------- shuts on dates


def _rule(rule) -> Recurrence:
    if not isinstance(rule, Recurrence):
        raise TypeError(
            "rule must be a Recurrence (Recurrence.yearly(...), "
            f"Recurrence.on([...]), ...); got {rule!r}."
        )
    return rule


def calendar_times(
    rule,
    start,
    end,
    *,
    unit: str = "hours",
    at=None,
    time_zone: Optional[str] = None,
) -> np.ndarray:
    """The rule's dates from ``start`` to ``end`` (both included), each at
    the clock time ``at`` (midnight by default), as real time since
    ``start``'s midnight at the site, in ``unit``: a diagram's clock.

    Examples
    --------
    >>> from repyability.schedule import Recurrence
    >>> from repyability.schedule._forecast import calendar_times
    >>> overhaul = Recurrence.yearly(month=11, weekday="Tuesday", nth=1)
    >>> calendar_times(
    ...     overhaul, "2026-11-14", "2029-12-31", unit="days"
    ... ).tolist()
    [353.0, 724.0, 1088.0]
    """
    first, last = _period(start, end)
    if unit not in UNITS:
        raise ValueError(
            f"unit must be one of {', '.join(map(repr, UNITS))}; got "
            f"{unit!r}."
        )
    clock_ = Clock(time_zone)
    origin = clock_.midnight(first)
    moments = _instants(_rule(rule).dates(first, last), clock_, at)
    return np.array(
        [(m - origin).total_seconds() / 3600.0 / UNITS[unit] for m in moments]
    )


def shutdown_spec(
    rule,
    start,
    end,
    *,
    duration: float,
    unit: str = "hours",
    at=None,
    time_zone: Optional[str] = None,
    cost: Optional[float] = None,
    scope=None,
    idle_ageing: Optional[bool] = None,
) -> dict:
    """A ``RepairableRBD`` shutdown from a rule on dates: its ``"times"``
    are the rule's dates from ``start`` to ``end`` at the clock time
    ``at``, on the diagram's clock (real time since ``start``'s midnight,
    in ``unit``). A rule such as "the first Tuesday of November" has no
    fixed period (364 or 371 days apart), so it goes in as given times.

    Parameters
    ----------
    rule : Recurrence
        When the shuts are.
    start, end : datetime.date or str
        The diagram's time 0 is ``start``'s midnight; the shuts from
        ``start`` to ``end``, both included.
    duration : float
        How long each shut lasts, in ``unit``.
    unit : str, optional
        The diagram's unit, by default hours.
    at : str or datetime.time, optional
        The clock time each shut starts, by default midnight.
    time_zone : str, optional
        The site's IANA zone (real hours across daylight saving); by
        default clock times as they are.
    cost, scope, idle_ageing : optional
        The shutdown's ``"cost"``, ``"scope"`` and ``"idle_ageing"``, as
        ``RepairableRBD(shutdowns=)`` takes them; left out when not given.

    Returns
    -------
    dict
        The spec for ``RepairableRBD(shutdowns={name: spec})``.

    Examples
    --------
    The overhaul on the first Tuesday of November, from 06:00 for 48
    hours, on a diagram whose time 0 is 14 November 2026:

    >>> from repyability.schedule import Recurrence, shutdown_spec
    >>> overhaul = Recurrence.yearly(month=11, weekday="Tuesday", nth=1)
    >>> spec = shutdown_spec(
    ...     overhaul, "2026-11-14", "2029-12-31", duration=48.0, at="06:00"
    ... )
    >>> spec["times"]
    [8478.0, 17382.0, 26118.0]
    """
    times = calendar_times(
        rule, start, end, unit=unit, at=at, time_zone=time_zone
    )
    if len(times) == 0:
        raise ValueError(
            f"The rule ({_rule(rule).describe()}) gives no dates from "
            f"{start} to {end}: no shuts to put on the diagram."
        )
    spec: Dict[str, Any] = {
        "times": [float(t) for t in times],
        "duration": duration,
    }
    for key, value in (
        ("cost", cost),
        ("scope", scope),
        ("idle_ageing", idle_ageing),
    ):
        if value is not None:
            spec[key] = value
    return spec


def opportunity_times(
    rule,
    start,
    end,
    *,
    unit: str = "hours",
    usage=None,
    at=None,
    time_zone: Optional[str] = None,
) -> np.ndarray:
    """``Opportunity.from_recurrence``'s times: the rule's dates from
    ``start`` to ``end`` on a part's model time. With ``usage``, operating
    time since the forecast's start (a life in operating hours): a date
    gone by then, at its clock time, is left out, and one the forecast does
    not reach is refused. Without, real time since ``start``'s midnight (a
    life in calendar time). Dates at the same operating time (shuts while
    the plant is idle) are one time."""
    if usage is None:
        return calendar_times(
            rule, start, end, unit=unit, at=at, time_zone=time_zone
        )
    usage = _usage(usage)
    if time_zone is not None and time_zone != usage.time_zone:
        raise ValueError(
            f"time_zone={time_zone!r}, but the usage forecast is in "
            f"{usage.time_zone!r}: the dates are read in the forecast's."
        )
    if unit not in UNITS:
        raise ValueError(
            f"unit must be one of {', '.join(map(repr, UNITS))}; got "
            f"{unit!r}."
        )
    first, last = _period(start, end)
    moments = _instants(_rule(rule).dates(first, last), usage._clock, at)
    begun = usage._clock.instant(usage.start, "start")
    times = [usage.model_time(m, unit=unit) for m in moments if m >= begun]
    return np.unique(np.array(times, float))
