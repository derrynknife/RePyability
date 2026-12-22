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
task's times on the part's clock. Each side's accrued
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

from . import _discount
from ._beyond import replaced_at_once
from ._forecast import (
    _YEAR_SECONDS,
    NPV_TOLERANCE,
    _accrued_npv,
    _model_label,
    _period_edges,
    _resolve_unit,
    _tolerance,
    _usage,
)
from ._service import Condition, Services, simulated  # noqa: F401
from ._task import _MAX_DUES, Task, _done_at
from ._usage import _Plain


@dataclass(frozen=True)
class Replaces:
    """What a task does: it replaces ``part`` with a new one every time it
    is done, whatever the part's age (and the part is replaced when it
    fails, too). Plain data for
    [`task_value`][repyability.schedule.task_value].

    Parameters
    ----------
    part : NonRepairable
        The part, with its life in the unit of the usage forecast's model
        time and its ``unplanned_cost`` (a failure's). Its
        ``planned_cost`` is the task's price unless the task has a
        ``cost``.
    """

    part: Any

    def __post_init__(self) -> None:
        from repyability.non_repairable import NonRepairable

        if not isinstance(self.part, NonRepairable):
            raise TypeError(
                "Replaces takes the part the task replaces, a "
                f"NonRepairable; got {self.part!r}."
            )

    def describe(self) -> str:
        """What the task does, in words."""
        return "replaces the part with a new one"


@dataclass(frozen=True)
class Finds:
    """What a task does: it tests ``device``, a protective device (a
    relief valve, a trip, a standby pump's start), for a failure nobody
    would otherwise see, and a failure it finds is repaired as new.
    Plain data for [`task_value`][repyability.schedule.task_value].

    Parameters
    ----------
    device : NonRepairable
        The device, with its life (a failure is hidden) in the unit of
        the usage forecast's model time. Its own costs are not used.
    demand_rate : float
        How often the protected event comes, per unit of the device's
        time, at least 0.
    consequence_cost : float
        What a demand that meets the device failed costs, at least 0.
    repair_cost : float, optional
        What repairing a failure costs, found by a test or shown by a
        demand; by default 0.
    demands_reveal : bool, optional
        Whether a demand that meets the device failed shows the failure,
        which is repaired as new then (the default), with the task and
        without it. False: only a test finds a failure, as
        [`failure_finding`][repyability.failure_finding] has it.
    coverage : float, optional
        The share of failures a test can see, more than 0 and at most 1;
        by default 1. A failure it cannot see is of a kind no test finds,
        and waits for a demand to show it (as a diagram's inspection
        ``"coverage"`` has it, with no full test).
    duration : float, optional
        How long a test takes the device off line, in its unit of time,
        at least 0; by default 0. While it is tested it does not age, and
        a demand then costs ``consequence_cost`` (in the costs and the
        unavailability, not in the failures a demand meets); two tests
        closer than it are refused. It is on the device's clock: on a
        duty plan, a test dated while the plant stands takes its
        duration from the first hours the plant next runs.
    """

    device: Any
    demand_rate: float = field(kw_only=True)
    consequence_cost: float = field(kw_only=True)
    repair_cost: float = field(default=0.0, kw_only=True)
    demands_reveal: bool = field(default=True, kw_only=True)
    coverage: float = field(default=1.0, kw_only=True)
    duration: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        from repyability.maintenance._decisions import (
            _check_protective,
            _number,
        )
        from repyability.non_repairable import NonRepairable

        if not isinstance(self.device, NonRepairable):
            raise TypeError(
                "Finds takes the device the task tests, a NonRepairable; "
                f"got {self.device!r}."
            )
        _check_protective(self.device)
        for name in (
            "demand_rate",
            "consequence_cost",
            "repair_cost",
            "duration",
        ):
            _number(getattr(self, name), name)
        if not (is_number(self.coverage) and 0.0 < self.coverage <= 1.0):
            raise ValueError(
                "coverage must be the share of failures a test can see, "
                f"more than 0 and at most 1; got {self.coverage!r}."
            )
        if not isinstance(self.demands_reveal, bool):
            raise ValueError(
                "demands_reveal must be True or False; got "
                f"{self.demands_reveal!r}."
            )

    def describe(self) -> str:
        """What the task does, in words."""
        return "tests the device for a hidden failure"


@dataclass(frozen=True)
class Inspects:
    """What a task does: it inspects ``part`` for a warning that comes
    ``pf_interval`` before it fails (a rise in vibration, a hot spot, a
    crack), and the part is replaced with a new one when an inspection
    finds it (on condition). Plain data for
    [`task_value`][repyability.schedule.task_value].

    Parameters
    ----------
    part : NonRepairable
        The part, with its life in the unit of the usage forecast's model
        time, replaced in no time, and its ``unplanned_cost`` (a
        failure's). Its ``planned_cost`` is what a replacement on a
        warning costs unless ``found_cost`` is given.
    pf_interval : float
        The time from the warning to the failure (the P-F interval), more
        than 0, in the part's unit, on its clock: a part whose life is
        shorter shows it from when it is put in.
    detection_probability : float, optional
        The chance an inspection finds a warning that is there, more than
        0 and at most 1; by default 1.
    found_cost : float, optional
        What replacing the part on a warning costs, at least 0; by
        default its ``planned_cost``.
    """

    part: Any
    pf_interval: float = field(kw_only=True)
    detection_probability: float = field(default=1.0, kw_only=True)
    found_cost: Optional[float] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        from repyability.maintenance._decisions import (
            _number,
            _replacement_time,
        )
        from repyability.non_repairable import NonRepairable

        if not isinstance(self.part, NonRepairable):
            raise TypeError(
                "Inspects takes the part the task inspects, a "
                f"NonRepairable; got {self.part!r}."
            )
        _number(self.pf_interval, "pf_interval", strict=True)
        p = _number(self.detection_probability, "detection_probability")
        if not 0.0 < p <= 1.0:
            raise ValueError(
                "detection_probability is a probability, more than 0 and "
                f"at most 1; got {self.detection_probability!r}."
            )
        if self.found_cost is not None:
            _number(self.found_cost, "found_cost")
        if _replacement_time(self.part) > 0.0:
            raise ValueError(
                "Inspects takes a part replaced in no time: an inspected "
                "part with a time_to_replace is not worked out. Give the "
                "NonRepairable no time_to_replace."
            )

    def describe(self) -> str:
        """What the task does, in words."""
        return "inspects the part for a warning before it fails"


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
        The same two costs undiscounted.
    failures_with, failures_without : numpy.ndarray
        The expected failures in each period with and without the task.
    failures_avoided : numpy.ndarray
        ``failures_without - failures_with``.
    total : dict
        The whole forecast's: ``with_task``, ``without_task``, ``value``,
        ``task_cost``, ``cost_with``, ``cost_without``,
        ``failures_with``, ``failures_without``, ``failures_avoided``
        and ``count`` (the times the task is done); with ``for_ever``,
        ``with_task_for_ever``, ``without_task_for_ever``,
        ``value_for_ever`` and ``npv_precision_for_ever``.
    precision : float
        How far the true total ``value`` can be from the one given: the
        two sides' present values are each within their integrals' error
        estimates of theirs (as ``FailuresByPeriod.npv_precision``), and
        ``Finds`` and ``Inspects`` add the error of the grid they are
        worked out on. 0 undiscounted with ``Replaces``.
    period_precision : float
        How far any one period's ``value`` can be from the one given. On
        a grid (``Finds``, ``Inspects``) a period can be further out than
        the whole forecast, over which the errors largely cancel;
        otherwise as ``precision``.
    eac : dict or None
        With a discount, the equivalent annual cost of ``with_task`` and
        ``without_task`` and of ``value`` over the forecast: the steady
        amount a year worth each.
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
        it does not run, its chance of being failed then); ``total`` has
        each over the whole forecast. None otherwise.
    method : str
        ``"exact"``, or ``"simulated"`` for a service with an effect.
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
    each side is the unit's own costs (its plan's prices) in the
    simulated runs, ``with_task`` adding the service's cost.

    With ``Finds``, "the part" is the device and a "failure" above is a
    demand that meets it failed: ``failures_with``, ``failures_without``
    and ``failures_avoided`` count those, and ``with_task`` is the
    tests' cost, the repairs' and those demands'.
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


def _price(task: Task, part, notes: List[str]) -> float:
    """The planned replacement's one price: the task's cost, else the
    part's planned cost; refused when both are given and differ, or
    neither is."""
    planned = getattr(part, "cp", None)
    if task.cost is not None and planned is not None:
        if not np.isclose(task.cost, planned, rtol=1e-12, atol=0.0):
            raise ValueError(
                f"Task {task.name!r} costs {task.cost:g} and the part's "
                f"planned_cost is {planned:g}: the task is the planned "
                "replacement, so they are one price. Give the same number "
                "to both, or leave one out."
            )
        return float(task.cost)
    if task.cost is not None:
        return float(task.cost)
    if planned is not None:
        notes.append(
            f"The task has no cost: each time it is done costs the part's "
            f"planned_cost, {planned:g}."
        )
        return float(planned)
    raise ValueError(
        f"Task {task.name!r} has no cost and the part has no "
        "planned_cost: give the task's cost= (what a planned replacement "
        "costs), or the part's planned_cost=."
    )


def _done_instants(task: Task, usage, notes: List[str]):
    """The task's dates in the forecast, each with the real seconds from
    the forecast's start to when it is done (``_done_at``, as
    ``Task.due``): on the day it falls due, its moment (a limit by use's
    the meter reaching its reading), a visit's day included; on a later
    day, that day's midnight. A date before the forecast starts (an
    overdue task, done at the start) counts at the start."""
    origin, start_s = usage._origin, usage._start_s
    span = usage._end_s - start_s
    last = (usage.end - timedelta(microseconds=1)).date()
    due = task.due(usage.start.date(), last, usage=usage)
    dates: List[date] = []
    seconds: List[float] = []
    for day, moment in zip(due.done, due.moments):
        when = _done_at(day, moment)
        s = (usage._clock.instant(when, "done") - origin).total_seconds()
        s = max(s - start_s, 0.0)
        if s < span:
            dates.append(day)
            seconds.append(s)
    notes.extend(due.notes)
    return due, dates, np.array(seconds, float)


#: When a task is done, for every kind of task's notes.
_WHEN_DONE = (
    "A calendar task is done at midnight of its date (or its visit's), a "
    "task by use when the meter reaches its reading (at a visit on that "
    "day, then; waiting for a later visit, at its midnight)"
)


def _once_an_instant(times: np.ndarray, window: float):
    """The distinct times on the part's clock the task is done at (within
    the window), and the first of the task's times at each: times with no
    running between them are one time for the part, the first doing what
    there is to do."""
    return np.unique(np.minimum(times, window), return_index=True)


def _run_to_failure_words(age: float, unit: str, failure_cost: float) -> str:
    """Without the task, a part run to failure, in words."""
    return (
        "Without the task: the part run to failure from the same age "
        f"({age:g} {unit}) over the same dates, replaced only when it "
        f"fails, at {failure_cost:g}."
    )


def _renewals(part, age: float, times: np.ndarray):
    """The part's expected failures from 0 to each of an array of model
    times, as a function: run to failure from ``age`` when ``times`` is
    empty, else renewed at each of ``times`` (from new after each)."""
    cuts = np.unique(times)
    starts = np.concatenate([[0.0], cuts[cuts > 0.0]])
    first_age = 0.0 if cuts.size and cuts[0] <= 0.0 else age
    lengths = np.append(np.diff(starts), np.inf)

    def expected(ends) -> np.ndarray:
        ends = np.asarray(ends, float)
        out = np.zeros(ends.shape)
        for k, (s, length) in enumerate(zip(starts, lengths)):
            ran = np.clip(ends - s, 0.0, length)
            if not np.any(ran > 0.0):
                continue
            out += np.asarray(
                part.failures(
                    ran, age=first_age if k == 0 else 0.0
                ).expected_failures,
                float,
            ).reshape(ends.shape)
        return out

    return expected


@dataclass(frozen=True)
class _Plan:
    """The two sides of a task's value: each a count of events that
    accrues with the part's operating time, at ``event_cost`` each, and,
    with the task, its own cost and ``extra`` at instants."""

    with_events: Callable[[np.ndarray], np.ndarray]
    without_events: Callable[[np.ndarray], np.ndarray]
    event_cost: float
    extra_seconds: np.ndarray  # costs at instants besides the task's own
    extra_amounts: np.ndarray
    with_words: str
    without_words: str
    notes: Tuple[str, ...]
    with_hidden: Any = None  # the device's hidden failures (Finds)
    without_hidden: Any = None
    found: Optional[np.ndarray] = None  # at each of extra_seconds
    # How far the costs worked out on a grid can be out, undiscounted: in
    # all, and in any one period (which can be further out).
    error: float = 0.0
    period_error: float = 0.0


def _replacing(part, price, failure_cost, age, unit, times, count) -> _Plan:
    """``Replaces``: block replacement at ``times`` against running to
    failure."""
    return _Plan(
        with_events=_renewals(part, age, times),
        without_events=_renewals(part, age, np.array([])),
        event_cost=failure_cost,
        extra_seconds=np.array([]),
        extra_amounts=np.array([]),
        with_words=(
            f"With the task: the part replaced with a new one each time "
            f"the task is done ({count} times in the forecast), at "
            f"{price:g} whatever its age, and when it fails, at "
            f"{failure_cost:g}; a failure does not move the task's dates."
        ),
        without_words=_run_to_failure_words(age, unit, failure_cost),
        notes=(
            f"{_WHEN_DONE}; a planned replacement takes no time on the "
            "part's clock.",
        ),
    )


def _testing(
    does: Finds, price, age, unit, times, done_s, window, count
) -> _Plan:
    """``Finds``: the device tested at ``times`` against never tested."""
    from repyability.maintenance._finding_window import _hidden

    demand = float(does.demand_rate)
    repair = float(does.repair_cost)
    consequence = float(does.consequence_cost)
    reveal = demand if does.demands_reveal else 0.0
    each = consequence + (repair if reveal > 0.0 else 0.0)
    # Tests at one time on the device's clock (it did not run between
    # them) are one test of it: the first finds what there is to find.
    every_test, at = _once_an_instant(times, window)
    # A test at 0 finds nothing (the device is working), but takes it off
    # line all the same.
    off = _OffLine(every_test, float(does.duration), window)
    first = at[every_test > 0.0]
    tests = every_test[every_test > 0.0]
    model = does.device.reliability
    tested = off.of(
        _hidden(
            model,
            age,
            off.aged(tests),
            float(off.aged(np.array([window]))[0]),
            reveal,
            coverage=float(does.coverage),
        )
    )
    never = _hidden(model, age, np.array([]), window, reveal)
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
        with_events=lambda ends: demand * tested.failed_time(ends),
        # A demand while the device is tested meets it off line.
        without_events=lambda ends: demand * never.failed_time(ends),
        event_cost=each,
        extra_seconds=np.r_[done_s[first], done_s[at]],
        # The demands while each test runs (inside the window), at its
        # start.
        extra_amounts=np.r_[
            repair * tested.found,
            demand * consequence * off.each_in_window(),
        ],
        error=(
            each * demand * (tested.time_error + never.time_error)
            + repair * tested.found_error
        ),
        period_error=(
            each * demand * (tested.period_error + never.period_error)
            + repair * tested.found_error
        ),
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
            f"{_WHEN_DONE}; "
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
        found=np.r_[tested.found, np.zeros(at.size)],
    )


class _OffLine:
    """Tests that take the device off line for ``duration`` of its time,
    from each of ``tests`` (increasing): its clock of ageing (the forecast's
    model time less the tests' time before), and the hidden failures on
    that clock read on the forecast's."""

    def __init__(self, tests: np.ndarray, duration: float, window: float):
        if duration > 0.0 and np.any(np.diff(tests) < duration):
            raise ValueError(
                "Two tests are closer than a test's duration "
                f"({duration:g}): a test must be over before the next."
            )
        self.tests, self.duration, self.window = tests, duration, window

    def testing(self, times: np.ndarray) -> np.ndarray:
        """The time spent in tests from 0 to each of ``times``."""
        times = np.asarray(times, float)
        if self.duration == 0.0 or not self.tests.size:
            return np.zeros(times.shape)
        spent = np.clip(times[..., None] - self.tests, 0.0, self.duration)
        return spent.sum(axis=-1)

    def each_in_window(self) -> np.ndarray:
        """Each test's time off line inside the window."""
        return np.clip(self.window - self.tests, 0.0, self.duration)

    def aged(self, times: np.ndarray) -> np.ndarray:
        return np.asarray(times, float) - self.testing(times)

    def of(self, hidden):
        if self.duration == 0.0:
            return hidden
        return _Aged(hidden, self)


class _Aged:
    """A device's hidden failures (``_finding_window._Solved``) on its
    ageing clock, read at the forecast's model times."""

    def __init__(self, hidden, off: _OffLine):
        self.hidden, self.off = hidden, off
        self.found = hidden.found
        self.time_error = hidden.time_error
        self.period_error = hidden.period_error
        self.found_error = hidden.found_error

    def failed_time(self, ends):
        return self.hidden.failed_time(self.off.aged(ends))

    def unavailability(self, ends):
        return self.hidden.unavailability(self.off.aged(ends))

    def down_time(self, ends):
        """The time failed or in a test, from 0 to each of ``ends``."""
        return self.failed_time(ends) + self.off.testing(ends)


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
    from repyability.maintenance._inspection_window import _inspected

    part = does.part
    failure_cost = float(part.cu)
    pf = float(does.pf_interval)
    p = float(does.detection_probability)
    # Inspections at one time on the part's clock (it did not run between
    # them) are one inspection of it: the first finds what there is.
    rounds, first = _once_an_instant(times, window)
    inspected = _inspected(part.reliability, age, rounds, window, pf, p)
    return _Plan(
        with_events=inspected.failures,
        without_events=_renewals(part, age, np.array([])),
        event_cost=failure_cost,
        extra_seconds=done_s[first],
        extra_amounts=found_cost * inspected.found,
        error=(
            failure_cost * inspected.failures_error
            + found_cost * inspected.found_error
        ),
        period_error=(
            failure_cost * inspected.period_error
            + found_cost * inspected.found_error
        ),
        with_words=(
            f"With the task: the part inspected each time the task is "
            f"done ({count} times in the forecast), at {price:g} an "
            f"inspection, for a warning {pf:g} {unit} before it fails, "
            f"found with chance {p:g}; a part whose warning is found "
            f"replaced with a new one then, at {found_cost:g}, and one "
            f"that fails replaced then, at {failure_cost:g}."
        ),
        without_words=_run_to_failure_words(age, unit, failure_cost),
        notes=(
            f"{_WHEN_DONE}; a replacement takes no time, and an inspection "
            "at the start can find the warning of the part in then.",
            "The warning shows the P-F interval before the failure on the "
            "part's clock (operating time), and every inspection while it "
            "shows finds it with the same chance.",
        ),
        found=inspected.found,
    )


def _in_periods(ends: np.ndarray, hidden) -> np.ndarray:
    """A device's mean unavailability in each period of operating time
    ending at ``ends``: its chance of being failed then where the period
    has none."""
    down = getattr(hidden, "down_time", hidden.failed_time)
    failed = np.diff(down(ends), prepend=0.0)
    ran = np.diff(ends, prepend=0.0)
    at = hidden.unavailability(ends)
    return np.where(ran > 0.0, failed / np.where(ran > 0.0, ran, 1.0), at)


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
    common = f"{_WHEN_DONE}; a service takes no time."
    if does.no_effect:
        why = (
            "a factor of 1 leaves the unit as old as it was"
            if does.effect is not None
            else "no effect was given"
        )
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
                    "(a maintenance.Restoration, or a schedule.Condition) "
                    "to credit it with a benefit.",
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
                f"value's interval is two-sided at {confidence:g}.",
            ),
        ),
        sim,
    )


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
    when it is done.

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
    cost: its value is minus its cost's present value, exactly. With an
    effect (a ``maintenance.Restoration``, or a fitted
    [`Condition`][repyability.schedule.Condition]) the plan's one-node
    diagram is simulated with the service at its dated times and without
    it, from one seed (common random numbers), each run priced with the
    plan's prices by period; the value is the mean difference, with its
    interval (``value_lower``, ``value_upper``).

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
        - 1``. By default None: today's prices.
    period : str, optional
        ``"day"``, ``"week"``, ``"month"`` (the default), ``"quarter"`` or
        ``"year"``.
    npv_tolerance : float, optional
        How close each side's failure cost is discounted, as for
        ``failures_by_period``; by default 1e-3.
    mc_samples : int, optional
        For a service with an effect: the runs of each side, by default
        4,000.
    seed : int, optional
        For a service with an effect: seeds the runs; by default one is
        drawn, and kept in the result.
    confidence : float, optional
        For a service with an effect: the level of the value's two-sided
        interval, by default 0.9.
    for_ever : bool, optional
        With a discount and ``Replaces``: the task's value for ever too,
        the forecast's window then the discounted long run past it where
        the duty keeps a steady pace, the task going on by its rule
        (``total`` then has ``"with_task_for_ever"``,
        ``"without_task_for_ever"``, ``"value_for_ever"`` and
        ``"npv_precision_for_ever"``). A task on dates that end, or by use,
        is refused, as ``Task.long_run_value`` refuses it; a task with no
        cost takes the part's ``planned_cost``, as over the window. By
        default False.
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
        no ``found_cost`` and no ``planned_cost``; or as ``Task.due`` and
        ``failures_by_period``.
    NotImplementedError
        With ``Finds``: more than 2,000 tests in the forecast; with
        ``Inspects``, more than 2,000 inspections, or inspections whose
        work would pass some 1e9 survival values (many within the P-F
        interval of each other), saying what to shorten; with
        ``for_ever``, a test, an inspection or a service (``Finds``,
        ``Inspects``, ``Services``).
        ``for_ever`` also refuses (``ValueError``, ``TypeError`` for
        one not True or False) no discount above 0, a task on dates
        that end or by use, a duty without a steady pace, and a task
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
        label = _model_label(life)
    else:
        part = does.device if isinstance(does, Finds) else does.part
        label = _model_label(getattr(part, "reliability", None))
    unit = _resolve_unit(unit, label, "life", notes, use=True)
    meter, scale = usage.reading(unit)
    if not (is_number(age) and 0.0 <= float(age) < np.inf):
        raise ValueError(f"age must be a number, at least 0; got {age!r}.")
    age = float(age)
    discount = _discount.yearly(discount)
    given, discount = discount, _discount.net(discount, escalation)
    for_ever = _for_ever_checked(for_ever, does, discount)
    if for_ever:
        # What has no value for ever (dates that end, a limit by use),
        # refused before any work, as Task.long_run_value refuses it; the
        # price, the task's or the part's planned_cost, is _price's.
        assert discount is not None
        task._check_for_ever(usage.start.date(), discount)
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
    elif isinstance(does, Replaces):
        failure_cost = getattr(part, "cu", None)
        if failure_cost is None:
            raise ValueError(
                "The part has no unplanned_cost: without a failure's cost "
                "the task saves nothing to set against its own. Give the "
                "NonRepairable unplanned_cost=."
            )
        price = _price(task, part, notes)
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
    due, dates, done_s = _done_instants(task, usage, notes)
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
    starts_s = usage._start_s
    clock_s = usage._start_s + done_s
    base = usage._at_s(meter, starts_s)
    times = (usage._at_s(meter, clock_s) - base) / scale
    times = np.maximum(np.asarray(times, float).reshape(done_s.shape), 0.0)

    def by_period(at_seconds, amounts=None) -> np.ndarray:
        index = np.minimum(
            np.searchsorted(seconds, at_seconds, side="right"), n - 1
        )
        return np.bincount(index, weights=amounts, minlength=n).astype(float)

    eac: Optional[Dict[str, float]] = None
    sim: Optional[Any] = None
    task_cost: np.ndarray = price * by_period(done_s)
    if isinstance(does, Services):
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
        precision = period_precision = 0.0
        if discount is None or discount == 0.0:
            money_task = task_cost
        else:
            factors = _discount.factor(discount, done_s / _YEAR_SECONDS)
            money_task = by_period(done_s, np.atleast_1d(price * factors))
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
        if isinstance(does, Replaces):
            plan = _replacing(
                part, price, failure_cost, age, unit, times, len(dates)
            )
        elif isinstance(does, Inspects):
            plan = _inspecting(
                does,
                price,
                found_cost,
                age,
                unit,
                times,
                done_s,
                float(ends[-1]),
                len(dates),
            )
        else:
            plan = _testing(
                does,
                price,
                age,
                unit,
                times,
                done_s,
                float(ends[-1]),
                len(dates),
            )
        each = plan.event_cost
        fails_with = np.diff(plan.with_events(ends), prepend=0.0)
        fails_without = np.diff(plan.without_events(ends), prepend=0.0)

        cost_with = each * fails_with + task_cost
        if plan.extra_seconds.size:
            cost_with = cost_with + by_period(
                plan.extra_seconds, plan.extra_amounts
            )
        cost_without = each * fails_without

        precision, period_precision = plan.error, plan.period_error
        if discount is None or discount == 0.0 or ends[-1] <= 0.0:
            money_with, money_without = cost_with, cost_without
            money_task = task_cost
        else:

            def side(expected):
                def costs(model_ends: np.ndarray) -> np.ndarray:
                    return each * np.diff(expected(model_ends), prepend=0.0)

                accrued, _, half = _accrued_npv(
                    usage, seconds, unit, discount, npv_tolerance, costs, notes
                )
                return accrued, half

            def at_instants(at_seconds, amounts) -> np.ndarray:
                factors = _discount.factor(
                    discount, at_seconds / _YEAR_SECONDS
                )
                return by_period(at_seconds, np.atleast_1d(amounts * factors))

            failures_with_pv, half_with = side(plan.with_events)
            failures_without_pv, half_without = side(plan.without_events)
            money_task = at_instants(done_s, price)
            money_with = failures_with_pv + money_task
            if plan.extra_seconds.size:
                money_with = money_with + at_instants(
                    plan.extra_seconds, plan.extra_amounts
                )
            money_without = failures_without_pv
            # A present value weighs what accrues by the discount when it
            # falls, from 1 to ``left`` at the end: so much of the whole's
            # error, and the rest of the most it is out on the way.
            left = float(
                _discount.factor(discount, seconds[-1] / _YEAR_SECONDS)
            )
            halves = half_with + half_without
            precision = (
                halves + left * plan.error + (1.0 - left) * plan.period_error
            )
            period_precision = halves + plan.period_error
    value = money_without - money_with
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
    gridded = (
        "part's failures and the warnings found are"
        if isinstance(does, Inspects)
        else "device's failed time is"
    )
    if plan.error > 0.0:
        notes.append(
            f"The {gridded} worked out on a grid, to within "
            f"{plan.error:.3g} of the costs in all (in the precision) and "
            f"{plan.period_error:.3g} in any one period (in "
            "period_precision)."
        )
    if discount is not None and isinstance(does, Services):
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
            f"side to within its error estimate ({precision:.3g} on the "
            "value in "
            "all); the task's cost from when it is done."
        )
    avoided = fails_without - fails_with
    if sim is None and isinstance(does, Services):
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
        hidden = {"found": by_period(plan.extra_seconds, plan.found)}
        total["found"] = float(np.sum(plan.found))
    if plan.with_hidden is not None:
        whole = np.array([ends[-1]])
        hidden["unavailability_with"] = _in_periods(ends, plan.with_hidden)
        hidden["unavailability_without"] = _in_periods(
            ends, plan.without_hidden
        )
        total["unavailability_with"] = float(
            _in_periods(whole, plan.with_hidden)[0]
        )
        total["unavailability_without"] = float(
            _in_periods(whole, plan.without_hidden)[0]
        )
    if for_ever:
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
        precision=float(precision),
        period_precision=float(period_precision),
        eac=eac,
        notes=tuple(notes),
        **hidden,
    )


#: How small the discount left past the last date summed must be, for a
#: task's value for ever.
_FAR = 1e-12
#: The most of a task's dates laid out for its value for ever: Task.due's
#: own limit, refused before any work (at 90% of it, the count being an
#: estimate), naming discount=.
_MOST_DATES = _MAX_DUES


def _for_ever_checked(for_ever, does, discount) -> bool:
    """``for_ever``, refused before any work where it cannot be had."""
    if not isinstance(for_ever, bool):
        raise TypeError(f"for_ever must be True or False; got {for_ever!r}.")
    if not for_ever:
        return False
    if not isinstance(does, Replaces):
        raise NotImplementedError(
            "for_ever=True values a replacement (Replaces); a test's, an "
            "inspection's or a service's value for ever is not worked out: "
            "value its window."
        )
    part = does.part
    replaced_at_once(part)
    if discount is None or not discount > 0.0:
        raise ValueError(
            "for_ever=True needs a discount above 0 (net of any "
            "escalation): otherwise the costs for ever add up without end."
        )
    return True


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

    pace, lag, cycle = _beyond.steady_cycle(usage, meter, scale)
    per_second = _discount.continuous(discount) / _YEAR_SECONDS
    rate = per_second / pace  # a unit of operating time
    span = usage._end_s - usage._start_s
    first = usage.start.date()
    last_day = date(9999, 12, 31)
    try:
        due = task.due(first, far)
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
    reach = math.exp(-per_second * (float(seconds[-1]) - span))
    if far == last_day and reach > _FAR * 1e3:
        raise ValueError(
            "The discount is too low for the task's dates to settle by the "
            "year 9999: give a higher discount=, or value the window "
            "(for_ever=False)."
        )
    # Each date on the part's clock through the plan's own cycle, so each
    # stretch is as long as the plan runs it (a weekend stretch nothing).
    later = end + _beyond.operating_after(cycle, seconds - span)
    at_end = math.exp(-per_second * span)
    with_failures, with_error = _beyond.replacement_beyond(
        part, age, window_times, end, later, rate
    )
    without, without_error = _beyond.run_to_failure_beyond(
        part, age, end, rate
    )
    # The planned replacements past the window, at the task's own dates
    # as Task.due lays them out from the forecast's start (its history in
    # the window carried on: its last time done, visits, second limit),
    # each discounted from its instant as the window's own are
    # (``task_value``'s ``at_instants``). Task.long_run_value would start
    # the task afresh at the window's end, on other dates.
    planned = price * float(
        np.sum(_discount.factor(discount, seconds / _YEAR_SECONDS))
    )
    swing = math.expm1(per_second * lag)
    # Past the last date summed, at most one replacement a day, each with
    # its stretch's failures: bounded by a day's discount summed for ever.
    longest = float(np.max(np.diff(later))) if later.size > 1 else 0.0
    most = price + float(part.cu) * float(
        np.asarray(part.failures([longest], age=0.0).expected_failures)[-1]
        if longest > 0.0
        else 0.0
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
    total["npv_precision_for_ever"] = (
        precision
        + at_end * (with_error + without_error)
        + swing * at_end * (with_failures + without)
        + left
    )
    per_year = pace * _YEAR_SECONDS
    notes.append(
        f"For ever: past the forecast's end ({usage.end}) the duty keeps "
        f"its average pace, {per_year:,.4g} {unit} a year (its moments "
        f"within {lag / 3600:.3g} h of it, in npv_precision_for_ever); the "
        f"task goes on by its dates ({len(later):,} of them summed, to "
        f"{due.done[-1]}), each replacement discounted from its date."
    )
