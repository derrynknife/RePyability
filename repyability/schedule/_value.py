"""What a scheduled task is worth: the cost with it against without it,
on real dates (UC-50 of this package's ``README.md``).

``task_value(task, does, usage)`` takes the task (its dates, from
``Task.due``), what it does to a part, as plain data, and the usage
forecast, and returns a ``TaskValue``: what the part costs with the task
and without it, and the difference, by calendar period and in all, as
present values with a ``discount``. What the task does is said by the
caller, not saved on the ``Task`` (that record is the caller's):

- ``Replaces(part)``: the task puts a new part in at every date it is
  done, whatever the part's age (block replacement on dates); without
  it, the part runs to failure.
- ``Finds(device, demand_rate=, consequence_cost=)``: the task tests a
  protective device for a hidden failure (UC-54) and has a failure it
  finds repaired; without it, the device is never tested.
- ``Inspects(part, pf_interval=, detection_probability=)``: the task
  inspects a part for a warning before it fails (on condition, UC-90),
  and the part is replaced when one is found; without it, the part runs
  to failure.
- ``Services(plan, effect=)``: the task services a unit without replacing
  it (UC-67): a cost alone, with no effect stated; simulated with it and
  without it (``_service.simulated``), with a restoration or a fitted
  condition; and with a ``HazardRatio`` (UC-111), as below.

Either way each side is a count of events that accrues with the part's
operating time, each at one cost (a part's failures; the demands that
meet a device failed), and costs at instants (the task's own; the
repairs of what a test finds). With ``Replaces``, between two of the
task's dates the part is a renewal process from new, so its expected
failures to any time are a sum of ``NonRepairable.failures`` over the
stretches between the dates. With ``Finds``, the device's chance of
being failed over time is ``maintenance._finding_window``'s, with the
tests at the task's times on the device's clock. With ``Inspects``, the
part's failures and the warnings found are
``maintenance._inspection_window``'s, with the inspections at the
task's times on the part's clock. With a ``HazardRatio``, the unit's are
``maintenance._serviced_counts``'s, serviced at the task's times and not
again. Each side's accrued
cost is discounted as ``failures_by_period`` discounts it
(``_forecast._accrued_npv``); a cost at an instant from that instant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from repyability.utils.checks import is_number
from repyability.utils.own_models import owns_models
from repyability.utils.roots import last_within

from . import _discount
from ._beyond import Spent, replaced_at_once, steady_duty
from ._does import (
    INSPECTED,
    REPLACED,
    WHEN_DONE,
    Finds,
    Inspects,
    Replaces,
    done_instants,
    on_the_clock,
    once_an_instant,
    one_price,
)
from ._forecast import (
    _YEAR_SECONDS,
    NPV_TOLERANCE,
    _accrued_npv,
    _model_label,
    _period_edges,
    _resolve_unit,
    _tolerance,
    _usage,
    _worth_error,
    warn_rough,
)
from ._on_dates import Renewed, dead_first
from ._service import (
    Condition,
    HazardRatio,
    Services,
    serviced,
    simulated,
    simulates,
)
from ._task import _MAX_DUES, Task, _done_at
from ._usage import _Plain


@dataclass(frozen=True)
class TaskValue(_Plain):
    """What a scheduled task is worth against not doing it: returned by
    [`task_value`][repyability.schedule.task_value].

    Money is a present value at the forecast's start when a ``discount``
    is given, and the plain expected cost otherwise. Each period's
    numbers are its own and add up to ``total``'s.

    Attributes
    ----------
    task : str
        The task's name.
    does : str
        What the task does, in words.
    with_words, without_words : str
        What "with the task" and "without it" were taken to mean.
    period : str
        ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``.
    starts, ends : tuple of datetime
        Each period's start and end at the site.
    unit : str
        The part's unit of time.
    age : float
        The part's age at the forecast's start, in ``unit``.
    dates : tuple of datetime.date
        The dates the task is done in the forecast.
    model_times : numpy.ndarray
        The part's clock (operating time since the forecast's start, in
        ``unit``) at each time the task is done.
    discount : float or None
        The yearly discount rate given; None when none was.
    with_task, without_task : numpy.ndarray
        What the part costs in each period with the task (its failures
        and the task's own cost) and without it (its failures): present
        values with a discount.
    value : numpy.ndarray
        ``without_task - with_task``: what the task saves in each period,
        net of its own cost (positive when it pays).
    task_cost : numpy.ndarray
        The task's own cost in each period (in ``with_task``).
    cost_with, cost_without : numpy.ndarray
        The same two costs undiscounted (at today's prices, or grown at the
        ``escalation`` of a serviced unit's plan).
    failures_with, failures_without : numpy.ndarray
        The expected failures in each period with and without the task.
    failures_avoided : numpy.ndarray
        ``failures_without - failures_with``.
    total : dict
        The whole forecast's: ``with_task``, ``without_task``, ``value``,
        ``task_cost``, ``cost_with``, ``cost_without``,
        ``failures_with``, ``failures_without``, ``failures_avoided``
        and ``count`` (the times the task is done); with ``for_ever`` and a
        discount, ``with_task_for_ever``, ``without_task_for_ever``,
        ``value_for_ever`` and ``npv_precision_for_ever``.
    precision : float
        How far the true total ``value`` can be from the one given: the
        two sides' present values are each within their integrals' error
        estimates of theirs (as ``FailuresByPeriod.npv_precision``), and
        ``Finds``, ``Inspects`` and a service with a ``HazardRatio`` add the
        error of the grid they are worked out on. 0 undiscounted with
        ``Replaces``, and with a ``HazardRatio`` of a unit repaired in
        place.
    period_precision : float
        How far any one period's ``value`` can be from the one given. On
        a grid (``Finds``, ``Inspects``, a service with a ``HazardRatio``) a
        period can be further out than the whole forecast, over which the
        errors largely cancel; otherwise as ``precision``.
    eac : dict or None
        With a discount, the equivalent annual cost of ``with_task`` and
        ``without_task`` and of ``value`` over the forecast: the steady
        amount a year worth each.
    eac_for_ever : dict or None
        With ``for_ever``, the same of what each comes to for ever
        (``with_task``, ``without_task``, ``value``, and the
        ``precision`` of ``value``): the steady amount a year, without
        end, worth it; with no discount, what each costs a year in the
        long run.
    notes : tuple of str
        What was assumed.
    found : numpy.ndarray or None
        With ``Finds``: the expected failures the tests find in each
        period; with ``Inspects``: the expected warnings the inspections
        find (``total["found"]`` in all). None otherwise.
    unavailability_with, unavailability_without : numpy.ndarray or None
        With ``Finds``: the device's mean unavailability in each period
        with the task and without it, the share of the period's
        operating time it is failed or off line for a test (in a period
        it does not run, its chance of being failed as the period starts, or
        1 if a test is under way); ``total`` has each over the whole
        forecast. None otherwise.
    method : str
        ``"exact"``, or ``"simulated"``: a service with a condition, or with
        a restoration that is not worked out or whose simulation was asked
        for.
    value_lower, value_upper : numpy.ndarray or None
        Simulated: each period's value's two-sided interval at
        ``confidence`` (``total`` has ``value_lower`` and ``value_upper``
        over the whole forecast). None when exact.
    confidence, n_simulations, seed : float, int, int or None
        Simulated: the interval's level, the runs and their seed (to
        repeat them). None when exact.

    With ``Services`` and no effect, the unit's own costs are the same
    with and without the service and are left out of both sides:
    ``with_task`` is the service's cost, ``without_task`` 0, and the
    failures are NaN (not worked out), none avoided. With an effect,
    each side is the unit's own costs, ``with_task`` adding the service's
    cost: its expected failures' at the plan's price or, simulated, those
    (at all the plan's prices) of the runs.

    With ``Finds``, "the part" is the device and a "failure" above is a
    demand that it cannot act on, failed or off line for a test:
    ``failures_with``, ``failures_without`` and ``failures_avoided`` count
    those, and ``with_task`` is the tests' cost, the repairs' and those
    demands'.
    """

    task: str
    does: str
    with_words: str
    without_words: str
    period: str
    starts: Tuple[datetime, ...]
    ends: Tuple[datetime, ...]
    unit: str
    age: float
    dates: Tuple[date, ...]
    model_times: np.ndarray
    discount: Optional[float]
    with_task: np.ndarray
    without_task: np.ndarray
    value: np.ndarray
    task_cost: np.ndarray
    cost_with: np.ndarray
    cost_without: np.ndarray
    failures_with: np.ndarray
    failures_without: np.ndarray
    failures_avoided: np.ndarray
    total: Dict[str, Any]
    precision: float
    period_precision: float
    eac: Optional[Dict[str, float]]
    notes: Tuple[str, ...]
    found: Optional[np.ndarray] = None
    unavailability_with: Optional[np.ndarray] = None
    unavailability_without: Optional[np.ndarray] = None
    method: str = "exact"
    value_lower: Optional[np.ndarray] = None
    value_upper: Optional[np.ndarray] = None
    confidence: Optional[float] = None
    n_simulations: Optional[int] = None
    seed: Optional[int] = None
    eac_for_ever: Optional[Dict[str, float]] = None

    def __repr__(self) -> str:
        money = "present value" if self.discount is not None else "cost"
        return (
            f"TaskValue({self.task!r} over {len(self.starts)} "
            f"{self.period}s from {self.starts[0]:%Y-%m-%d}: {money} with "
            f"{self.total['with_task']:.6g}, without "
            f"{self.total['without_task']:.6g}, value "
            f"{self.total['value']:.6g}; failures avoided "
            f"{self.total['failures_avoided']:.4g})"
        )


def _run_to_failure_words(age: float, unit: str, failure_cost: float) -> str:
    """Without the task, a part run to failure, in words."""
    return (
        "Without the task: the part run to failure from the same age "
        f"({age:g} {unit}) over the same dates, replaced only when it "
        f"fails, at {failure_cost:g}."
    )


@dataclass(frozen=True)
class _Plan:
    """The two sides of a task's value: each a count of events that
    accrues with the part's operating time, in each stretch of it from 0
    that ends at one of the times given, at ``event_cost`` each, and
    those of the parts put in that are dead on arrival; and, with the task,
    its own cost, ``extra`` at instants and the events that come while it
    is done, at ``off_cost`` each."""

    with_events: Callable[[np.ndarray], np.ndarray]
    without_events: Callable[[np.ndarray], np.ndarray]
    event_cost: float
    extra_seconds: np.ndarray  # costs at instants besides the task's own
    extra_amounts: np.ndarray
    with_words: str
    without_words: str
    notes: Tuple[str, ...]
    # The demands that come while a device is under test, in each stretch.
    with_off: Callable[[np.ndarray], np.ndarray] = np.zeros_like
    off_cost: float = 0.0
    with_hidden: Any = None  # the device's hidden failures (Finds)
    without_hidden: Any = None
    found: Optional[np.ndarray] = None  # at each of extra_seconds
    # How far each side's costs worked out on a grid (with the task, without
    # it) can be out, undiscounted: in all, and in any one period (which can
    # be further out).
    error: np.ndarray = field(default_factory=lambda: np.zeros(2))
    period_error: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # What the side without the task costs a unit of the part's time in the
    # long run, where that is known: a cycle's cost over its mean length.
    without_rate: Optional[float] = None
    # The parts put in dead on arrival that are expected, events too: at the
    # start, on either side, and at instants with the task.
    dead_at_start: float = 0.0
    dead_seconds: np.ndarray = field(default_factory=lambda: np.array([]))
    dead_then: np.ndarray = field(default_factory=lambda: np.array([]))
    # When the rate its events come at changes, on the part's clock: with the
    # task, and without it.
    bends: Tuple[np.ndarray, np.ndarray] = (np.array([]), np.array([]))

    def dead_on_arrival(
        self, seconds: np.ndarray, discount: Optional[float]
    ) -> np.ndarray:
        """The events of each side (with the task, without it) that parts
        dead on arrival are, in each period ending at ``seconds``; with a
        ``discount``, times what money is worth then."""
        start = _amounts(seconds, np.zeros(1), self.dead_at_start, discount)
        then = _amounts(seconds, self.dead_seconds, self.dead_then, discount)
        return np.array([start + then, start])


def _in_each(by: Callable[[np.ndarray], np.ndarray]) -> Callable:
    """How much of what there is ``by`` each time falls in each stretch."""
    return lambda ends: np.diff(by(ends), prepend=0.0)


def _replacing(part, price, failure_cost, age, unit, times, done_s) -> _Plan:
    """``Replaces``: block replacement at ``times`` against running to
    failure."""
    count, renewed = done_s.size, Renewed(part, age, times)
    return _Plan(
        with_events=renewed.in_each,
        without_events=Renewed(part, age, np.array([])).in_each,
        event_cost=failure_cost,
        extra_seconds=np.array([]),
        extra_amounts=np.array([]),
        dead_at_start=0.0 if age else renewed.dead,
        dead_seconds=done_s,
        dead_then=np.full(count, renewed.dead),
        bends=(times, np.array([])),
        with_words=(
            f"With the task: the part replaced with a new one each time "
            f"the task is done ({count} times in the forecast), at "
            f"{price:g} whatever its age, and when it fails, at "
            f"{failure_cost:g}; a failure does not move the task's dates."
        ),
        without_words=_run_to_failure_words(age, unit, failure_cost),
        notes=(REPLACED,),
    )


def _testing(
    does: Finds, price, age, unit, times, done_s, ends, count
) -> _Plan:
    """``Finds``: the device tested at ``times`` against never tested, over
    the periods ending at ``ends``."""
    from repyability.maintenance._decisions import _mean_life, _survival_at
    from repyability.maintenance._finding_window import _tested

    demand = float(does.demand_rate)
    repair = float(does.repair_cost)
    consequence = float(does.consequence_cost)
    reveal = demand if does.demands_reveal else 0.0
    each = consequence + (repair if reveal > 0.0 else 0.0)
    # Tests at one time on the device's clock (it did not run between
    # them) are one test of it: the first finds what there is to find.
    window = float(ends[-1])
    tests, first = once_an_instant(times, window)
    model = does.device.reliability
    tested = _tested(
        model,
        age,
        tests,
        window,
        reveal,
        coverage=float(does.coverage),
        duration=float(does.duration),
        marks=ends,
    )
    never = _tested(model, age, np.array([]), window, reveal, marks=ends)
    # Never tested, it is failed from each failure to the next demand, or if
    # a demand shows nothing for good.
    if reveal > 0.0:
        without_rate = each / (_mean_life(model) + 1.0 / demand)
    else:
        lasts = float(_survival_at(model, float(np.finfo(float).max)))
        without_rate = each * demand * (1.0 - lasts)
    if does.demands_reveal:
        shown = (
            f", and shows the failure, repaired then at {repair:g}"
            if demand > 0.0
            else ""
        )
        left = (
            "a failure stays until a demand meets it, which costs "
            f"{consequence:g} and has it repaired at {repair:g}"
        )
    else:
        shown = "; only a test finds a failure"
        left = (
            "a failure is never found, and every demand after it costs "
            f"{consequence:g}"
        )
    return _Plan(
        with_events=_in_each(lambda t: demand * tested.failed_time(t)),
        without_events=_in_each(lambda t: demand * never.failed_time(t)),
        event_cost=each,
        extra_seconds=done_s[first],
        extra_amounts=repair * tested.found,
        # A demand while the device is tested meets it off line, and shows
        # nothing.
        with_off=_in_each(lambda t: demand * tested.off.testing(t)),
        off_cost=consequence,
        bends=(np.append(times, times + does.duration), np.array([])),
        error=np.array(
            [
                each * demand * tested.time_error
                + repair * tested.found_error,
                each * demand * never.time_error,
            ]
        ),
        period_error=np.array(
            [
                each * demand * tested.period_error
                + repair * tested.found_error,
                each * demand * never.period_error,
            ]
        ),
        without_rate=without_rate,
        with_words=(
            f"With the task: the device tested each time the task is "
            f"done ({count} times in the forecast), at {price:g} a test; "
            f"a failure a test finds repaired as new at {repair:g}; a "
            f"demand (at a rate of {demand:g}, in {unit}) that meets "
            f"the device failed costs {consequence:g}{shown}."
        ),
        without_words=(
            "Without the task: the device never tested, from the same "
            f"age ({age:g} {unit}) over the same dates: {left}."
        ),
        notes=(
            "The device is taken to be working at the forecast's start. "
            f"{WHEN_DONE}; "
            + (
                "a test and a repair take no time"
                if not does.duration
                else f"a test takes the device off line for {does.duration:g}"
                f" {unit} (not ageing; a demand then costs "
                f"{consequence:g}), a repair no time"
            )
            + (
                ", and a test never misses a failure."
                if does.coverage == 1.0
                else f", and a test sees {does.coverage:.4g} of the failures "
                "(the rest wait for a demand)."
            ),
            "Demands come at random, at their rate per unit of the "
            f"device's own time ({unit}), so only while it runs, and "
            "independently of the device.",
        ),
        with_hidden=tested,
        without_hidden=never,
        found=tested.found,
    )


def _inspecting(
    does: Inspects,
    price,
    found_cost,
    age,
    unit,
    times,
    done_s,
    window,
    count,
) -> _Plan:
    """``Inspects``: the part inspected at ``times`` for a warning against
    run to failure."""
    from repyability.maintenance._decisions import _mean_life
    from repyability.maintenance._inspection_window import _inspected

    part = does.part
    failure_cost = float(part.cu)
    pf = float(does.pf_interval)
    p = float(does.detection_probability)
    # Inspections at one time on the part's clock (it did not run between
    # them) are one inspection of it: the first finds what there is.
    rounds, first = once_an_instant(times, window)
    left = kept = Renewed(part, age, np.array([])).in_each
    found, errors = np.zeros(0), (0.0, 0.0)
    if rounds.size:  # (Else the two sides are the same.)
        inspected = _inspected(part.reliability, age, rounds, window, pf, p)
        kept, found = inspected.in_each, inspected.found
        errors = inspected.cost_errors(failure_cost, found_cost)
    return _Plan(
        with_events=kept,
        without_events=left,
        event_cost=failure_cost,
        extra_seconds=done_s[first],
        extra_amounts=found_cost * found,
        error=np.array([errors[0], 0.0]),
        period_error=np.array([errors[1], 0.0]),
        dead_at_start=0.0 if age else dead_first(part),
        dead_seconds=done_s[first],
        dead_then=dead_first(part) * found,
        bends=(np.append(times, times + pf), np.array([])),
        without_rate=failure_cost / _mean_life(part.reliability),
        with_words=(
            f"With the task: the part inspected each time the task is "
            f"done ({count} times in the forecast), at {price:g} an "
            f"inspection, for a warning {pf:g} {unit} before it fails, "
            f"found with chance {p:g}; a part whose warning is found "
            f"replaced with a new one then, at {found_cost:g}, and one "
            f"that fails replaced then, at {failure_cost:g}."
        ),
        without_words=_run_to_failure_words(age, unit, failure_cost),
        notes=INSPECTED,
        found=found,
    )


def _serviced_or_not(
    does: Services,
    task: Task,
    price: float,
    usage,
    age: float,
    unit: str,
    times: np.ndarray,
    window: float,
    count: int,
    notes: List[str],
) -> _Plan:
    """``Services`` of a unit whose failures can be worked out: serviced at
    ``times`` against never serviced again."""
    from repyability.maintenance._dead_on_arrival import dead_share
    from repyability.maintenance._decisions import _mean_life
    from repyability.maintenance._serviced_counts import (
        ServicesAt,
        expected_serviced,
    )

    found = serviced(does, notes)
    if callable(does.plan.salvage):
        raise NotImplementedError(
            "The plan's salvage goes by the unit's age, and how old the unit "
            "is at the end is not worked out with a HazardRatio: give the "
            "salvage as a number (which is the same with the service and "
            "without), or leave it out."
        )
    a_failure = float(found.part.cu)
    each = found.does(task, usage, unit, age, notes)
    sides = [ServicesAt(at, **each) for at in (tuple(times), ())]
    kept, left = (
        expected_serviced(found.part, age, side, window) for side in sides
    )
    errors = [side.cost_errors(a_failure, 0.0) for side in (kept, left)]
    dead = 0.0
    if age == 0.0:  # (Repaired in place, it is not dead again.)
        dead = (
            dead_share(found.part.reliability)
            if found.in_place
            else dead_first(found.part)
        )
    without_rate = None
    if not found.in_place and found.overdue is None:
        without_rate = a_failure / _mean_life(found.part.reliability)
    return _Plan(
        with_events=kept.in_each,
        without_events=left.in_each,
        event_cost=a_failure,
        extra_seconds=np.array([]),
        extra_amounts=np.array([]),
        dead_at_start=dead,
        bends=(sides[0]._bends(), sides[1]._bends()),
        error=np.array([error for error, _ in errors]),
        period_error=np.array([error for _, error in errors]),
        without_rate=without_rate,
        with_words=(
            f"With the task: the unit serviced each time the task is done "
            f"({count} times in the forecast), at {price:g} a time; a "
            f"failure costs {a_failure:g}."
        ),
        without_words=(
            f"Without the task: the unit from the same age ({age:g} {unit}) "
            "over the same dates, not serviced again."
        ),
        notes=(f"{WHEN_DONE}; a service takes no time.", found.put_right),
    )


def _amounts(
    ends: np.ndarray, at: np.ndarray, amounts, discount: Optional[float]
) -> np.ndarray:
    """What ``amounts`` that fall ``at`` instants come to in each period
    ending at ``ends`` (both in seconds from the forecast's start): as
    present values with a ``discount``."""
    if discount:
        amounts = amounts * _discount.factor(discount, at / _YEAR_SECONDS)
    index = np.minimum(np.searchsorted(ends, at, side="right"), ends.size - 1)
    weights = np.broadcast_to(np.asarray(amounts, float), at.shape)
    return np.bincount(index, weights=weights, minlength=ends.size)


def _costs(plan: _Plan):
    """What each side (with the task, without it) costs as the part's time
    passes, but for what it costs at instants: in each stretch of it ending
    at ``ends``, whether or not its clock has stood there."""
    each = plan.event_cost

    def with_task(ends: np.ndarray, _=None) -> np.ndarray:
        failed = each * plan.with_events(ends)
        return failed + plan.off_cost * plan.with_off(ends)

    def without(ends: np.ndarray, _=None) -> np.ndarray:
        return each * plan.without_events(ends)

    return with_task, without


def _warn_rough(what: str, costs, errors, asked: float, where: str) -> None:
    """Say so where a side (with the task, without it) may be further out
    than it is to be without a word (``warn_rough``)."""
    for side, cost, error in zip(("with", "without"), costs, errors):
        name = f"{what} {side} the task"
        warn_rough(name, float(cost), float(error), asked, where)


def _accrued(
    plan: _Plan,
    usage,
    unit: str,
    seconds: np.ndarray,
    discount: Optional[float],
    tolerance: float,
    notes: List[str],
) -> Tuple[List[np.ndarray], np.ndarray]:
    """What the events of each side (with the task, without it) cost in
    each period ending at ``seconds``, as present values with a
    ``discount``, and how far each one's integral can be out."""
    found, halves = [], []
    for costs, bends in zip(_costs(plan), plan.bends):
        if discount:
            money, _, half = _accrued_npv(
                usage,
                seconds,
                unit,
                discount,
                tolerance,
                costs,
                notes,
                bends=bends,
            )
            halves.append(half)
        else:
            money = costs(on_the_clock(usage, unit, seconds))
            halves.append(0.0)
        found.append(money)
    return found, np.array(halves)


def _in_periods(ends: np.ndarray, hidden, begun) -> np.ndarray:
    """A device's mean unavailability in each period of operating time
    ending at ``ends``: where the period has none, what it is as the period
    starts, when ``begun`` of its tests have been."""
    down = np.diff(hidden.down_time(ends), prepend=0.0)
    ran = np.diff(ends, prepend=0.0)
    return np.array(
        [
            lost / time if time > 0.0 else hidden.standing(end, count)
            for lost, time, end, count in zip(down, ran, ends, begun)
        ]
    )


def _servicing(
    does: Services,
    price: float,
    usage,
    unit: str,
    age: float,
    times: np.ndarray,
    done_s: np.ndarray,
    seconds: np.ndarray,
    discount: Optional[float],
    mc_samples: Optional[int],
    seed,
    confidence: float,
    count: int,
) -> Tuple[_Plan, Any]:
    """``Services``: the words and notes of a service's two sides, and,
    with an effect, its simulated runs (``_service.simulated``); None
    for a service with no effect, which is valued exactly."""
    from repyability.value._rates import per_unit

    from ._usage import UNITS

    words = (
        f"With the task: the unit serviced each time the task is done "
        f"({count} times in the forecast), at {price:g} a time"
    )
    common = f"{WHEN_DONE}; a service takes no time."
    if does.no_effect:
        why = "no effect was given"
        if isinstance(does.effect, HazardRatio):
            why = "a ratio of 1 leaves its hazard as it was"
        elif does.effect is not None:
            why = "a factor of 1 leaves the unit as old as it was"
        return (
            _Plan(
                with_events=np.zeros_like,
                without_events=np.zeros_like,
                event_cost=0.0,
                extra_seconds=np.array([]),
                extra_amounts=np.array([]),
                with_words=(
                    f"{words}, with no effect on its life ({why}): the "
                    "service is an accepted cost. The unit's own costs are "
                    "the same with and without it, and are left out of "
                    "both sides."
                ),
                without_words=(
                    "Without the task: the unit as it is; its own costs, "
                    "the same as with the task, left out."
                ),
                notes=(
                    common,
                    "The service's effect on the life was taken as none: "
                    "its value is minus its own cost. State an effect "
                    "(a maintenance.Restoration, a schedule.Condition or a "
                    "schedule.HazardRatio) to credit it with a benefit.",
                ),
            ),
            None,
        )
    # The diagram's clock is calendar time: in the life's unit, or in
    # hours for a life in a unit of use (its duty a rate of that use).
    use = None if unit in UNITS else unit
    clock_unit = "hours" if use is not None else unit
    hours = UNITS[clock_unit]
    clock = done_s / 3600.0 / hours
    ends = seconds / 3600.0 / hours
    rate = 0.0 if not discount else per_unit(discount, hours)
    # (The way back, where the runs were asked for and not needed.)
    instead = (
        ""
        if simulates(does, count)
        else " Give neither mc_samples nor seed to have it worked out instead."
    )
    try:
        sim = simulated(
            does,
            usage,
            clock_unit,
            age,
            clock,
            ends,
            rate,
            mc_samples,
            seed,
            confidence,
            use=use,
        )
    except NotImplementedError as error:
        raise NotImplementedError(f"{error}{instead}") from error
    return (
        _Plan(
            with_events=np.zeros_like,
            without_events=np.zeros_like,
            event_cost=0.0,
            extra_seconds=np.array([]),
            extra_amounts=np.array([]),
            with_words=(
                f"{words}, {does.describe()[len('services the unit, '):]}; "
                "the unit's failures, repairs and downtime at its plan's "
                "prices."
            ),
            without_words=(
                "Without the task: the same plan from the same age "
                f"({age:g} {unit}) over the same dates, never serviced."
            ),
            notes=(
                common,
                f"Simulated: {sim.n} runs of each side from seed "
                f"{sim.seed}, on the same random numbers (the unit draws "
                "the same failures until a service changes them); the "
                f"value's interval is two-sided at {confidence:g}.{instead}",
            ),
        ),
        sim,
    )


@owns_models
def task_value(
    task,
    does,
    usage,
    *,
    age: float = 0.0,
    unit: Optional[str] = None,
    discount: Optional[float] = None,
    escalation: Optional[float] = None,
    period: str = "month",
    npv_tolerance: float = NPV_TOLERANCE,
    mc_samples: Optional[int] = None,
    seed: Optional[int] = None,
    confidence: float = 0.9,
    for_ever: bool = False,
    year_start=1,
) -> TaskValue:
    """What a scheduled task is worth against not doing it, by calendar
    period and in all: the part's cost with the task, without it, and the
    difference, as present values with a ``discount``.

    ``Replaces(part)``: the task puts a new part in at every date it is
    done (``Task.due`` over the forecast, with its visits, second limit
    and ``resets``), whatever the part's age, and a failure in between is
    replaced too without moving the dates (block replacement on dates).
    Without the task the part runs to failure from the same age over the
    same dates. Between two of the task's dates the part is a renewal
    process from new, so the expected failures are
    [`NonRepairable.failures`][repyability.NonRepairable.failures]' over
    each stretch (exact); a failure costs the part's ``unplanned_cost``
    and the task its ``cost``. A failure's cost is discounted from when
    it is expected to fall, as
    [`failures_by_period`][repyability.schedule.failures_by_period]
    discounts it (to within ``precision``), and the task's own cost from
    when it is done. A new part dead on arrival fails on the day it is put
    in, whether or not the plant runs then.

    ``Finds(device, demand_rate=, consequence_cost=, repair_cost=)``: the
    task tests a protective device for a hidden failure at every date it
    is done, at the task's ``cost`` a test, and a failure it finds is
    repaired as new. Demands come at ``demand_rate`` per unit of the
    device's time, and one that meets the device failed costs
    ``consequence_cost`` (and, by default, shows the failure, which is
    repaired then). Without the task the device is never tested. The
    device's chance of being failed over time, with the tests at the
    task's times on its clock, is that of
    [`failure_finding_window`][repyability.failure_finding_window]'s
    model, with a test's ``coverage`` and ``duration`` besides
    (numerical, its error in ``precision``); the demands' cost is
    discounted as it accrues, and a test and the repair of what it finds
    from when the task is done. The result's "failures" are then the
    demands that meet the device failed, and it has the failures
    ``found`` and the device's unavailability with and without the task.

    ``Inspects(part, pf_interval=, detection_probability=)``: the task
    inspects the part for a warning that comes ``pf_interval`` before it
    fails, at the task's ``cost`` an inspection; a warning there is found
    with ``detection_probability``, and the part is then replaced with a
    new one at its ``planned_cost`` (or ``found_cost``). A part that fails
    is replaced then, at its ``unplanned_cost``. Without the task the part
    runs to failure. Its failures and the warnings found, with the
    inspections at the task's times on its clock, are worked out on a
    grid forward from its age (numerical, the error in ``precision``);
    the result has the warnings ``found``.

    ``Services(plan, effect=)``: the task services the unit without
    replacing it. With no effect (the default) the service is an accepted
    cost: its value is minus its cost's present value, exactly. With a
    ``maintenance.Restoration`` each service takes some of the unit's age
    away; with a [`HazardRatio`][repyability.schedule.HazardRatio] it keeps
    the unit on its life, and without the task the unit is overdue from its
    last service on. The expected failures of each side are worked out from
    the hazard the unit runs through: exact for a unit repaired in place
    (``ImperfectRepair(q=1)``), and numerical, the error in ``precision``,
    for one its failures renew.
    With a fitted [`Condition`][repyability.schedule.Condition], or a
    restoration of a unit whose repairs take time, restore it partly or have
    prices drawn at random, or whose plan has a salvage or terms of its own,
    the plan's one-node diagram is simulated instead, with the service at
    its dated times and without it, from one seed (common random numbers),
    each run priced with the plan's prices by period; the value is the mean
    difference, with its interval (``value_lower``, ``value_upper``). Give
    ``mc_samples`` or ``seed`` to have a restoration simulated anyway.

    Parameters
    ----------
    task : Task
        The task, by the calendar or by use (``every=Usage(...)``). A
        calendar task is done at midnight of its date (or of its visit);
        a task by use when the meter reaches its reading (at a visit on
        that day, then; waiting for a later visit, at its midnight).
    does : Replaces, Finds, Inspects or Services
        What the task does. ``Replaces(part)``: the part a
        ``NonRepairable`` with an ``unplanned_cost``; its
        ``planned_cost`` is the task's price where the task has no
        ``cost``, and given both, they must agree. ``Finds(device,
        demand_rate=, consequence_cost=)``: the device a
        ``NonRepairable``, the task's ``cost`` a test's. ``Inspects(part,
        pf_interval=)``: the part a ``NonRepairable`` with an
        ``unplanned_cost``, the task's ``cost`` an inspection's.
        ``Services(plan, effect=)``: the task's ``cost`` a service's.
    usage : UsageForecast
        The map between dates and the part's operating time
        ([`DutyPlan.forecast`][repyability.schedule.DutyPlan.forecast], or
        ``UsageForecast.calendar`` for a life in calendar time); its
        start is "now", and its span the window valued.
    age : float, optional
        The part's age at the forecast's start, in ``unit``; by default 0.
        A device that is tested is taken to be working then.
    unit : str, optional
        The unit the part's life is in; by default the one its model's
        label names, else hours (with a note).
    discount : float, optional
        A yearly discount rate (0.07 for 7% a year): money is then a
        present value at the forecast's start. By default None: plain
        expected costs.
    escalation : float, optional
        With ``discount``, the effective yearly rate every cost
        escalates at from its price today (0.03 for 3% a year): the
        present values (and ``eac``) take each cost grown to when it
        falls, at the net yearly rate ``(1 + discount) / (1 + escalation)
        - 1``. By default None: today's prices, but for a serviced unit
        whose plan has an ``escalation`` of its own (one or the other).
    period : str, optional
        ``"day"``, ``"week"``, ``"month"`` (the default), ``"quarter"`` or
        ``"year"``.
    npv_tolerance : float, optional
        How close each side's failure cost is discounted, as for
        ``failures_by_period``; by default 1e-3.
    mc_samples : int, optional
        For a service with a restoration or a condition: simulate it, with
        so many runs of each side; by default 4,000 where it is simulated.
    seed : int, optional
        For a service with a restoration or a condition: simulate it, the
        runs seeded with this; by default one is drawn where it is
        simulated, and kept in the result.
    confidence : float, optional
        For a service that is simulated: the level of the value's two-sided
        interval, by default 0.9.
    for_ever : bool, optional
        The task's value for ever too: the forecast's window, then the
        task going on by its rule where the duty keeps a steady pace. With
        a discount, ``total`` then has ``"with_task_for_ever"``,
        ``"without_task_for_ever"``, ``"value_for_ever"`` and
        ``"npv_precision_for_ever"``, and ``eac_for_ever`` the steady
        amounts a year worth them; with none, ``eac_for_ever`` is what
        each side costs a year in the long run. A task on dates that end,
        or by use, is refused, as ``Task.long_run_value`` refuses it; a
        task with no cost takes the part's ``planned_cost``, as over the
        window. By default False.
    year_start : int or str, optional
        The month a year starts in, for years and quarters by ``period``:
        1 to 12 or a name (``7`` for a financial year from 1 July); by
        default 1, the calendar year.
        A financial year is named by the year it ends in (July 2026 to June
        2027 is 2027), and its quarters belong to that year.

    Returns
    -------
    TaskValue

    Raises
    ------
    TypeError
        ``task`` is not a ``Task``, or ``does`` is not a ``Replaces``,
        ``Finds``, ``Inspects`` or ``Services``.
    ValueError
        The part has no ``unplanned_cost``; the task and the part give
        two prices for the planned replacement, or neither gives one; a
        task that tests or inspects has no ``cost``; with ``Inspects``,
        no ``found_cost`` and no ``planned_cost``; or as ``Task.due``
        and ``failures_by_period``.
    NotImplementedError
        With ``Finds``: more than 2,000 tests in the forecast; with
        ``Inspects``, more than 2,000 inspections, or inspections whose
        work would pass some 1e9 survival values (many within the P-F
        interval of each other), saying what to shorten; with
        ``for_ever``, a service that is simulated, a part replaced in some
        time, and a test, an inspection or a service whose dates do not
        come to cost the same from one stretch of them to the next within
        2,000 of them (a unit repaired in place, whose failures become
        more and more frequent, has no yearly cost at all: give a
        discount).
        ``for_ever`` also refuses (``ValueError``, ``TypeError`` for
        one not True or False) a discount below the escalation, a task on
        dates that end or by use, a duty without a steady pace, and a task
        with more dates to lay out at its discount than ``Task.due``
        takes (refused at an estimated 900,000, 90% of its million).

    Examples
    --------
    A pump's wear ring (Weibull, scale 9,000 operating hours, shape 2.5),
    5,200 h old, $4,800 when it fails; a new one ($600) at every
    6-monthly service; the pump runs Monday to Friday, 06:00 to 22:00:

    >>> import surpyval as surv
    >>> from repyability import NonRepairable
    >>> from repyability.schedule import (
    ...     DutyPlan, Recurrence, Replaces, Shifts, Task, task_value
    ... )
    >>> ring = NonRepairable(
    ...     surv.Weibull.from_params([9000.0, 2.5]), unplanned_cost=4800.0
    ... )
    >>> service = Task(
    ...     "new wear ring",
    ...     every=Recurrence.every(6, "months", "2026-12-01"),
    ...     cost=600.0,
    ... )
    >>> usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
    ...     "2026-11-16", "2027-12-01"
    ... )
    >>> worth = task_value(service, Replaces(ring), usage, age=5200.0)
    >>> [str(d) for d in worth.dates]
    ['2026-12-01', '2027-06-01']
    >>> total = worth.total
    >>> round(total["with_task"], 2), round(total["without_task"], 2)
    (1550.82, 2987.56)
    >>> round(total["value"], 2), round(total["failures_avoided"], 3)
    (1436.74, 0.549)
    """
    if not isinstance(task, Task):
        raise TypeError(f"task must be a Task; got {task!r}.")
    if not isinstance(does, (Replaces, Finds, Inspects, Services)):
        raise TypeError(
            "does must say what the task does: Replaces(part) for a task "
            "that puts a new part in, Finds(device, demand_rate=, "
            "consequence_cost=) for a test of a hidden failure, "
            "Inspects(part, pf_interval=) for an inspection for a "
            "warning, or Services(plan, effect=) for a service. Got "
            + repr(does)
            + "."
        )
    usage = _usage(usage)
    notes: List[str] = []
    if isinstance(does, Services):
        life = None if does.plan is None else does.plan.life
        if isinstance(does.effect, Condition):
            life = does.effect.life
    else:
        part = does.device if isinstance(does, Finds) else does.part
        life = getattr(part, "reliability", None)
    unit = _resolve_unit(unit, _model_label(life), "life", notes, use=True)
    meter, scale = usage.reading(unit)
    if not (is_number(age) and 0.0 <= float(age) < np.inf):
        raise ValueError(f"age must be a number, at least 0; got {age!r}.")
    age = float(age)
    discount = _discount.yearly(discount)
    given, discount = discount, _discount.net(discount, escalation)
    for_ever = _for_ever_checked(for_ever, does, discount, mc_samples, seed)
    if for_ever:
        # What has no value for ever (dates that end, a limit by use),
        # refused before any work, as Task.long_run_value refuses it; the
        # price, the task's or the part's planned_cost, is _price's.
        task._check_for_ever(usage.start.date(), discount or None)
        if discount and isinstance(does, Replaces):
            # Refused here, before any work, where there are too many dates.
            far = _dates_for_ever(task, usage, discount)
    npv_tolerance = _tolerance(npv_tolerance)
    if isinstance(does, Services):
        if task.cost is None:
            raise ValueError(
                f"Task {task.name!r} has no cost: give the task's cost=, "
                "what one service costs (0.0 if it is free)."
            )
        price = float(task.cost)
        grows = getattr(does.plan, "escalation", None)
        if grows is not None and not does.no_effect:
            if escalation is not None:
                raise ValueError(
                    "The plan has an escalation of its own, and escalation= "
                    "gives one to every cost: give one of the two."
                )
            notes.append(
                "The unit's prices grow at its plan's own escalation "
                f"({grows:g} per unit of time): its costs, undiscounted "
                "too, are at the prices of when they fall."
            )
    elif isinstance(does, Replaces):
        failure_cost = getattr(part, "cu", None)
        if failure_cost is None:
            raise ValueError(
                "The part has no unplanned_cost: without a failure's cost "
                "the task saves nothing to set against its own. Give the "
                "NonRepairable unplanned_cost=."
            )
        price = one_price(task, part, notes)
    elif isinstance(does, Inspects):
        if task.cost is None:
            raise ValueError(
                f"Task {task.name!r} has no cost: give the task's cost=, "
                "what one inspection costs (0.0 if it is free)."
            )
        price = float(task.cost)
        if getattr(part, "cu", None) is None:
            raise ValueError(
                "The part has no unplanned_cost: without a failure's cost "
                "an inspection saves nothing to set against its own. Give "
                "the NonRepairable unplanned_cost=."
            )
        found_cost = (
            getattr(part, "cp", None)
            if does.found_cost is None
            else does.found_cost
        )
        if found_cost is None:
            raise ValueError(
                "No price for a replacement on a warning: give Inspects "
                "found_cost=, or the NonRepairable planned_cost=."
            )
        found_cost = float(found_cost)
    elif task.cost is None:
        raise ValueError(
            f"Task {task.name!r} has no cost: give the task's cost=, what "
            "one test costs (0.0 if it is free)."
        )
    else:
        price = float(task.cost)

    found, seconds = _period_edges(usage, period, year_start)
    n = seconds.size
    ends = np.atleast_1d(usage.model_time(list(found.ends), unit=unit))
    ends = np.maximum.accumulate(np.maximum(ends, 0.0))
    due, dates, done_s = done_instants(task, usage, notes)
    retire_at = getattr(getattr(does, "plan", None), "retire_at", None)
    if isinstance(does, Services) and retire_at is not None:
        # The unit is retired on its plan (on the diagram's clock, the
        # forecast's calendar time in ``unit``): no service after it.
        from ._usage import UNITS

        kept = done_s / 3600.0 / UNITS[unit] <= retire_at
        if not kept.all():
            notes.append(
                f"The plan retires the unit {retire_at:g} {unit} into the "
                f"forecast: the {int((~kept).sum())} service(s) after it "
                "are not done."
            )
            dates = [d for d, k in zip(dates, kept) if k]
            done_s = done_s[kept]
    times = on_the_clock(usage, unit, done_s)

    eac: Optional[Dict[str, float]] = None
    sim: Optional[Any] = None
    task_cost: np.ndarray = price * _amounts(seconds, done_s, 1.0, None)
    # A service is valued apart from the other tasks where it is its cost
    # alone, with no effect, or is simulated.
    apart = isinstance(does, Services) and (
        does.no_effect or simulates(does, len(dates), mc_samples, seed)
    )
    if apart:
        plan, sim = _servicing(
            does,
            price,
            usage,
            unit,
            age,
            times,
            done_s,
            seconds,
            discount,
            mc_samples,
            seed,
            confidence,
            len(dates),
        )

        def past(on, done, edges, other) -> Spent:
            """Its own cost alone, and nothing without it."""
            mine = _amounts(edges, done, price, discount)
            return Spent(np.array([mine, np.zeros(edges.size)]), known=0.0)

        precision = period_precision = np.zeros(2)
        money_task = task_cost
        if discount:
            money_task = _amounts(seconds, done_s, price, discount)
        if sim is None:
            fails_with = np.full(n, np.nan)
            fails_without = np.full(n, np.nan)
            cost_with, cost_without = task_cost, np.zeros(n)
            money_with, money_without = money_task, np.zeros(n)
        else:
            fails_with, fails_without = sim.failures_with, sim.failures_without
            cost_with = sim.with_cost + task_cost
            cost_without = sim.without_cost
            money_with = sim.with_money + money_task
            money_without = sim.without_money
    else:

        def sides(
            usage, age: float, done_s, times, ends, notes: List[str]
        ) -> _Plan:
            """The two sides over the periods ending at ``ends``, of a part
            ``age`` old, the task done at ``done_s`` (``times`` on the
            part's clock, as ``ends`` are)."""
            count, window = done_s.size, float(ends[-1])
            if isinstance(does, Replaces):
                return _replacing(
                    part, price, failure_cost, age, unit, times, done_s
                )
            if isinstance(does, Inspects):
                return _inspecting(
                    does,
                    price,
                    found_cost,
                    age,
                    unit,
                    times,
                    done_s,
                    window,
                    count,
                )
            if isinstance(does, Services):
                return _serviced_or_not(
                    does,
                    task,
                    price,
                    usage,
                    age,
                    unit,
                    times,
                    window,
                    count,
                    notes,
                )
            return _testing(does, price, age, unit, times, done_s, ends, count)

        def past(on, done, edges, other) -> Spent:
            """What each side costs in each stretch of a longer forecast
            ending at ``edges``, the task done at ``done``; ``other``, of a
            part that starts as old as half of those ``age`` old reach."""
            start = _half_gone(life, age) if other else age
            at, ends = (on_the_clock(on, unit, s) for s in (done, edges))
            plan = sides(on, start, done, at, ends, [])
            (kept, left), halved = _accrued(
                plan, on, unit, edges, discount, LONG_TOLERANCE, []
            )
            dead = plan.event_cost * plan.dead_on_arrival(edges, discount)
            kept, left = kept + dead[0], left + dead[1]
            kept = kept + _amounts(edges, done, price, discount)
            kept = kept + _amounts(
                edges, plan.extra_seconds, plan.extra_amounts, discount
            )
            known = plan.without_rate
            if known is not None:
                known *= steady_duty(on, meter, scale).pace * _YEAR_SECONDS
            return Spent(
                np.array([kept, left]), known, halved, plan.period_error
            )

        plan = sides(usage, age, done_s, times, ends, notes)
        dead_with, dead_without = plan.dead_on_arrival(seconds, None)
        fails_with = dead_with + plan.with_events(ends) + plan.with_off(ends)
        fails_without = dead_without + plan.without_events(ends)

        cost_with, cost_without = (costs(ends) for costs in _costs(plan))
        cost_with = cost_with + plan.event_cost * dead_with + task_cost
        cost_without = cost_without + plan.event_cost * dead_without
        if plan.extra_seconds.size:
            cost_with = cost_with + _amounts(
                seconds, plan.extra_seconds, plan.extra_amounts, None
            )

        precision, period_precision = plan.error, plan.period_error
        if discount is None or discount == 0.0:
            money_with, money_without = cost_with, cost_without
            money_task = task_cost
        else:
            (kept, money_without), halves = _accrued(
                plan, usage, unit, seconds, discount, npv_tolerance, notes
            )
            money_task = _amounts(seconds, done_s, price, discount)
            dead_with, dead_without = plan.dead_on_arrival(seconds, discount)
            money_with = kept + plan.event_cost * dead_with + money_task
            money_without = money_without + plan.event_cost * dead_without
            if plan.extra_seconds.size:
                money_with = money_with + _amounts(
                    seconds, plan.extra_seconds, plan.extra_amounts, discount
                )
            precision = halves + _worth_error(
                discount, seconds[-1], plan.error, plan.period_error
            )
            period_precision = halves + plan.period_error
    value = money_without - money_with
    _warn_rough(
        "The window's cost",
        (float(np.sum(money_with)), float(np.sum(money_without))),
        precision,
        npv_tolerance if discount else 0.0,
        "precision",
    )
    if discount is not None:
        years = float(seconds[-1]) / _YEAR_SECONDS
        eac = {
            key: _discount.equivalent_annual(
                float(np.sum(amounts)), discount, years
            )
            for key, amounts in (
                ("with_task", money_with),
                ("without_task", money_without),
                ("value", value),
            )
        }
    notes.append(
        "Operating time comes from the duty plan "
        f"({usage.describe()}); the part's age is at the forecast's start."
    )
    notes.extend(plan.notes)
    gridded = "device's failed time is"
    if isinstance(does, Inspects):
        gridded = "part's failures and the warnings found are"
    elif isinstance(does, Services):
        gridded = "unit's failures are"
    if plan.error.sum() > 0.0:
        notes.append(
            f"The {gridded} worked out on a grid, to within "
            f"{plan.error.sum():.3g} of the costs in all (in the precision) "
            f"and {plan.period_error.sum():.3g} in any one period (in "
            "period_precision)."
        )
    if discount is not None and apart:
        notes.append(
            f"{_discount.words(given, usage.start, escalation)} The "
            "service's cost is discounted from when it is done"
            + (
                "; each run's costs from when they fell."
                if sim is not None
                else "."
            )
        )
    elif discount is not None:
        notes.append(
            f"{_discount.words(given, usage.start, escalation)} A failure's "
            "expected "
            "cost is discounted from when it is expected to fall, each "
            f"side to within its error estimate ({precision.sum():.3g} on the "
            "value in "
            "all); the task's cost from when it is done."
        )
    avoided = fails_without - fails_with
    if sim is None and apart:
        avoided = np.zeros(n)  # no effect: none avoided
    total = {
        "with_task": float(np.sum(money_with)),
        "without_task": float(np.sum(money_without)),
        "value": float(np.sum(value)),
        "task_cost": float(np.sum(money_task)),
        "cost_with": float(np.sum(cost_with)),
        "cost_without": float(np.sum(cost_without)),
        "failures_with": float(np.sum(fails_with)),
        "failures_without": float(np.sum(fails_without)),
        "failures_avoided": float(np.sum(avoided)),
        "count": len(dates),
    }
    hidden: Dict[str, Any] = {}
    if sim is not None:
        total["value_lower"] = sim.total_lower - total["task_cost"]
        total["value_upper"] = sim.total_upper - total["task_cost"]
        hidden = {
            "method": "simulated",
            "value_lower": sim.lower - money_task,
            "value_upper": sim.upper - money_task,
            "confidence": float(confidence),
            "n_simulations": sim.n,
            "seed": sim.seed,
        }
    if plan.found is not None:
        hidden = {
            "found": _amounts(seconds, plan.extra_seconds, plan.found, None)
        }
        total["found"] = float(np.sum(plan.found))
    if plan.with_hidden is not None:
        starts_s = np.concatenate([[0.0], seconds[:-1]])
        # (The device's tests: several dates while its clock stands are one.)
        begun = np.searchsorted(plan.extra_seconds, starts_s, side="right")
        for side, device, tests in (
            ("with", plan.with_hidden, begun),
            ("without", plan.without_hidden, np.zeros(n, int)),
        ):
            hidden[f"unavailability_{side}"] = _in_periods(ends, device, tests)
            total[f"unavailability_{side}"] = float(
                _in_periods(ends[-1:], device, tests[:1])[0]
            )
    eac_for_ever: Optional[Dict[str, float]] = None
    if for_ever and not (discount and isinstance(does, Replaces)):
        pace = steady_duty(usage, meter, scale).pace
        eac_for_ever = _value_repeated(
            task,
            does,
            0.0 if life is None else _half_gone(life, 0.0) / pace,
            usage,
            discount,
            (
                _replaced_past(part, meter, scale, unit, price)
                if isinstance(does, Replaces)
                else past
            ),
            precision,
            total,
            notes,
        )
    elif for_ever:
        assert far is not None and discount
        _value_for_ever(
            task,
            does,
            part,
            usage,
            meter,
            scale,
            unit,
            age,
            times,
            float(ends[-1]),
            price,
            discount,
            precision,
            total,
            notes,
            far,
        )
        eac_for_ever = _a_year_for_ever(total, discount)
    return TaskValue(
        task=task.name,
        does=does.describe(),
        with_words=plan.with_words,
        without_words=plan.without_words,
        period=period,
        starts=found.starts,
        ends=found.ends,
        unit=unit,
        age=age,
        dates=tuple(dates),
        model_times=times,
        discount=given,
        with_task=np.asarray(money_with, float),
        without_task=np.asarray(money_without, float),
        value=np.asarray(value, float),
        task_cost=np.asarray(money_task, float),
        cost_with=cost_with,
        cost_without=cost_without,
        failures_with=fails_with,
        failures_without=fails_without,
        failures_avoided=avoided,
        total=total,
        precision=float(precision.sum()),
        period_precision=float(period_precision.sum()),
        eac=eac,
        eac_for_ever=eac_for_ever,
        notes=tuple(notes),
        **hidden,
    )


#: How close what accrues on a forecast taken further is discounted, for a
#: task's value for ever.
LONG_TOLERANCE = 1e-6
#: The most of a service's dates followed to where the discount leaves next
#: to nothing, where the unit is repaired in place: its failures are then a
#: sum over the services, with no grid.
MOST_IN_PLACE = 20_000
#: How small the discount left past the last date summed must be, for a
#: task's value for ever.
_FAR = 1e-12
#: The most of a task's dates laid out for its value for ever: Task.due's
#: own limit, refused before any work (at 90% of it, the count being an
#: estimate), naming discount=.
_MOST_DATES = _MAX_DUES


def _for_ever_checked(for_ever, does, discount, mc_samples, seed) -> bool:
    """``for_ever``, refused before any work where it cannot be had."""
    if not isinstance(for_ever, bool):
        raise TypeError(f"for_ever must be True or False; got {for_ever!r}.")
    if not for_ever:
        return False
    if isinstance(does, Services) and simulates(does, 0, mc_samples, seed):
        raise NotImplementedError(
            "for_ever=True needs the unit's failures worked out, and with "
            "this service they are simulated (a fitted condition, a "
            "restoration of a unit whose repairs take time or restore it "
            "partly, or the runs asked for with mc_samples or seed): value "
            "its window (for_ever=False)."
        )
    if isinstance(does, Replaces):
        replaced_at_once(does.part)
    if discount is not None and discount < 0.0:
        raise ValueError(
            "for_ever=True needs a discount no lower than the escalation "
            f"(net, they are {_discount.percent(discount)} a year): "
            "otherwise the costs for ever add up without end, and grow."
        )
    return True


def _half_gone(life, age: float) -> float:
    """The age half the units ``age`` old reach, of those that ever fail."""
    from repyability.maintenance._decisions import _survival_at

    def alive(at: float) -> float:
        return float(_survival_at(life, at))

    most = float(np.finfo(float).max)
    with np.errstate(all="ignore"):
        now, never = alive(age), alive(most)
        half = never + 0.5 * (now - never)
        if not never < half < now:
            return age
        return last_within(lambda at: alive(at) >= half, age, most)


def _too_many(count: str, discount: float) -> ValueError:
    """The refusal of more of a task's dates than are laid out."""
    return ValueError(
        f"for_ever=True would sum the part's failures over {count} of the "
        f"task's dates (to where a discount of {_discount.percent(discount)} "
        f"a year has fallen to {_FAR:g}): give a higher discount=, or value "
        "the window (for_ever=False)."
    )


def _dates_for_ever(task, usage, discount: float) -> date:
    """How far the task's dates are laid out for its value for ever: to
    where the discount has fallen to ``_FAR``. Refused, before any work,
    where a count from a year of the task's dates passes 90% of
    ``_MOST_DATES`` (an estimate: ``Task.due`` refuses past it)."""
    years = math.log(1.0 / _FAR) / _discount.continuous(discount)
    last_day = date(9999, 12, 31)
    try:
        far = (usage.end + timedelta(days=365.25 * years)).date()
    except OverflowError:
        far = last_day
    far = min(far, last_day)
    first = usage.start.date()

    # The task's dates a day over a year from its first date (its rule
    # may start after the forecast), over the days from it to ``far``.
    def until(day: date, days: int) -> date:  # never past ``far``
        return day + timedelta(days=min(days, (far - day).days))

    expected, at = 0.0, first
    while not expected and at < far:
        done = task.due(at, until(at, 366)).done
        if done:
            year = len(task.due(done[0], until(done[0], 365)).done)
            expected = year / 366.0 * (far - done[0]).days
        at = until(at, 367)
    if expected > 0.9 * _MOST_DATES:
        raise _too_many(f"some {expected:,.0f}", discount)
    return far


def _dates_beyond(
    task, usage, discount: float, far: date
) -> Tuple[np.ndarray, date]:
    """When the task is done after the forecast, to ``far`` (seconds from
    the forecast's start), and the last date."""
    span = usage._end_s - usage._start_s
    try:
        due = task.due(usage.start.date(), far)
    except ValueError as error:
        raise ValueError(
            f"for_ever=True needs the task's dates for ever: {error}"
        ) from None
    except RuntimeError:  # more dates than Task.due lays out
        raise _too_many(f"more than {_MAX_DUES:,}", discount) from None
    clock_ = usage._clock
    seconds = np.array(
        [
            (
                clock_.instant(_done_at(d, m), "d") - usage._origin
            ).total_seconds()
            - usage._start_s
            for d, m in zip(due.done, due.moments)
        ]
    )
    seconds = seconds[seconds >= span]
    if not seconds.size:
        raise ValueError(
            "for_ever=True needs a task done again after the forecast: "
            f"{task.name!r} has no date from its end to {far}, where a "
            f"discount of {_discount.percent(discount)} a year has fallen "
            f"to {_FAR:g} (value the window, or the part run to failure "
            "for ever with failures_by_period(for_ever=True))."
        )
    per_second = _discount.continuous(discount) / _YEAR_SECONDS
    reach = math.exp(-per_second * (float(seconds[-1]) - span))
    if far == date(9999, 12, 31) and reach > _FAR * 1e3:
        raise ValueError(
            "The discount is too low for the task's dates to settle by the "
            "year 9999: give a higher discount=, or value the window "
            "(for_ever=False)."
        )
    return seconds, due.done[-1]


def _a_year_for_ever(total: Dict[str, Any], discount: float):
    """The steady amounts a year, for ever, worth ``total``'s."""

    def a_year(npv: float) -> float:
        return _discount.equivalent_annual(npv, discount, math.inf)

    found = {
        side: a_year(total[f"{side}_for_ever"])
        for side in ("with_task", "without_task", "value")
    }
    found["precision"] = a_year(total["npv_precision_for_ever"])
    return found


def _replaced_past(part, meter: str, scale: float, unit: str, price: float):
    """What a part replaced on the task's dates, and one run to failure, cost
    on a longer forecast, at no discount: each stretch between dates starts
    with a new part, so its failures are worked out from its length alone."""
    from repyability.maintenance._decisions import _mean_life
    from repyability.maintenance._options import _failure_costs

    def past(on, done, edges, other) -> Spent:
        ran = np.diff(on_the_clock(on, unit, edges), prepend=0.0)
        mine = price + _failure_costs(part, 0.0, ran, 0.0)
        # (One replaced again before it runs may be dead on arrival too.)
        mine[ran == 0.0] += float(part.cu) * dead_first(part)
        a_unit = float(part.cu) / _mean_life(part.reliability)
        known = a_unit * steady_duty(on, meter, scale).pace * _YEAR_SECONDS
        off = 2.0 * float(part.cu) * part._failures_error(float(ran.max()), 0)
        return Spent(
            np.array([mine, a_unit * ran]),
            known,
            off=np.array([off * ran.size, 0.0]),
        )

    return past


def _value_repeated(
    task,
    does,
    half_life: float,
    usage,
    discount: Optional[float],
    past: Callable[..., Spent],
    precision: np.ndarray,
    total: Dict[str, Any],
    notes: List[str],
) -> Dict[str, float]:
    """The task's value for ever where the dates past the forecast come to
    cost the same a year (``_beyond.repeated``): into ``total`` with a
    discount, and what each side costs a year. Half the units live
    ``half_life`` seconds of the calendar."""
    from repyability.maintenance._serviced_counts import MAX_SERVICES

    from ._beyond import repeated

    # At first, to where most units have been renewed several times over, or
    # next to nothing is left of the discount.
    reach = 400.0
    if discount:
        reach = min(12.0 / _discount.continuous(discount), reach)
    years = min(max(8.0 * half_life / _YEAR_SECONDS, 1.0), reach)
    most = MAX_SERVICES
    if discount and isinstance(does, Services) and not does.no_effect:
        most = MOST_IN_PLACE if serviced(does, []).in_place else most
    window = np.array([total["with_task"], total["without_task"]])
    found = repeated(task, usage, discount, past, window, most, years)
    notes.append(
        f"For ever: the forecast is taken on to {found.to}, the duty and the "
        "task going on as they are. By then the task's dates cost the same a "
        "year wherever they are taken, from this start as from another, and "
        "so they go on, without end."
    )
    whole = window + found.costs if discount else found.costs
    _warn_rough(
        "The cost for ever",
        whole,
        precision + found.error if discount else found.error,
        0.0,
        "npv_precision_for_ever" if discount else "eac_for_ever['precision']",
    )
    with_task, without_task = (float(cost) for cost in whole)
    if not discount:
        return {
            "with_task": with_task,
            "without_task": without_task,
            "value": without_task - with_task,
            "precision": float(found.error.sum()),
        }
    total["with_task_for_ever"] = with_task
    total["without_task_for_ever"] = without_task
    total["value_for_ever"] = without_task - with_task
    total["npv_precision_for_ever"] = float((precision + found.error).sum())
    return _a_year_for_ever(total, discount)


def _value_for_ever(
    task,
    does,
    part,
    usage,
    meter,
    scale,
    unit,
    age,
    window_times,
    end,
    price,
    discount,
    precision,
    total,
    notes,
    far: date,
) -> None:
    """The task's value for ever (``Replaces``): the window's totals and
    the discounted long run past it (``_beyond``), into ``total``."""
    from . import _beyond

    duty = _beyond.steady_duty(usage, meter, scale)
    per_second = _discount.continuous(discount) / _YEAR_SECONDS
    rate = per_second / duty.pace  # a unit of operating time
    span = usage._end_s - usage._start_s
    seconds, last = _dates_beyond(task, usage, discount, far)
    # Each date on the part's clock through the plan's own cycle, so each
    # stretch is as long as the plan runs it (a weekend stretch nothing).
    later = end + duty.after(seconds - span)
    at_end = math.exp(-per_second * span)
    with_failures, with_error = _beyond.replacement_beyond(
        part, age, window_times, end, later, rate, duty
    )
    without, without_error = _beyond.run_to_failure_beyond(
        part, age, end, rate, duty
    )
    # The planned replacements past the window, at the task's own dates
    # as Task.due lays them out from the forecast's start (its history in
    # the window carried on: its last time done, visits, second limit),
    # each discounted from its instant as the window's own are
    # (``task_value``'s ``at_instants``), with those of the parts put in
    # that are dead on arrival. Task.long_run_value would start the task
    # afresh at the window's end, on other dates.
    dead = dead_first(part)
    each_time = price + float(part.cu) * dead
    planned = each_time * float(
        np.sum(_discount.factor(discount, seconds / _YEAR_SECONDS))
    )
    # Past the last date summed, at most one replacement a day, each with
    # its stretch's failures: bounded by a day's discount summed for ever.
    longest = float(np.max(np.diff(later))) if later.size > 1 else 0.0
    most = price + float(part.cu) * float(
        np.asarray(part.failures([longest], age=0.0).expected_failures)[-1]
        if longest > 0.0
        else dead
    )
    day = math.exp(-per_second * 86400.0)
    left = most * math.exp(-per_second * float(seconds[-1])) * day / (1 - day)
    with_beyond = at_end * with_failures + planned
    without_beyond = at_end * without
    total["with_task_for_ever"] = total["with_task"] + with_beyond
    total["without_task_for_ever"] = total["without_task"] + without_beyond
    total["value_for_ever"] = (
        total["without_task_for_ever"] - total["with_task_for_ever"]
    )
    errors = precision + at_end * np.array([with_error, without_error])
    errors[0] += left
    total["npv_precision_for_ever"] = float(errors.sum())
    _warn_rough(
        "The cost for ever",
        (total["with_task_for_ever"], total["without_task_for_ever"]),
        errors,
        0.0,
        "npv_precision_for_ever",
    )
    per_year = duty.pace * _YEAR_SECONDS
    notes.append(
        f"For ever: past the forecast's end ({usage.end}) the duty keeps "
        f"its pace, {per_year:,.4g} {unit} a year, each failure discounted "
        f"from when the plan's own runs bring it; the "
        f"task goes on by its dates ({len(later):,} of them summed, to "
        f"{last}), each replacement discounted from its date."
    )
