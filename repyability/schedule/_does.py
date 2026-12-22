"""What a scheduled task does, as plain data, and when it is done: for
``task_value`` (what the task is worth) and ``failures_by_period`` (what
the part does with it)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, List, Optional

import numpy as np

from repyability.utils.checks import is_number

from ._task import Task, _done_at


@dataclass(frozen=True)
class Replaces:
    """What a task does: it replaces ``part`` with a new one every time it
    is done, whatever the part's age (and the part is replaced when it
    fails, too). Plain data for
    [`task_value`][repyability.schedule.task_value] and, with the task as
    its ``task=``,
    [`failures_by_period`][repyability.schedule.failures_by_period].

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
    [`task_value`][repyability.schedule.task_value] and, with the task as
    its ``task=``,
    [`failures_by_period`][repyability.schedule.failures_by_period].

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
        from repyability.maintenance._decisions import _replacement_time
        from repyability.maintenance._inspection_counts import (
            check_inspection,
        )
        from repyability.non_repairable import NonRepairable

        if not isinstance(self.part, NonRepairable):
            raise TypeError(
                "Inspects takes the part the task inspects, a "
                f"NonRepairable; got {self.part!r}."
            )
        check_inspection(
            self.pf_interval, self.detection_probability, self.found_cost
        )
        if _replacement_time(self.part) > 0.0:
            raise ValueError(
                "Inspects takes a part replaced in no time: an inspected "
                "part with a time_to_replace is not worked out. Give the "
                "NonRepairable no time_to_replace."
            )

    def describe(self) -> str:
        """What the task does, in words."""
        return "inspects the part for a warning before it fails"


def one_price(task: Task, part, notes: List[str]) -> float:
    """What a task that replaces ``part`` costs each time, which is what a
    planned replacement of it does: the task's cost, else the part's
    planned cost; refused when both are given and differ, or neither
    is."""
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


def done_instants(task: Task, usage, notes: List[str]):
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
WHEN_DONE = (
    "A calendar task is done at midnight of its date (or its visit's), a "
    "task by use when the meter reaches its reading (at a visit on that "
    "day, then; waiting for a later visit, at its midnight)"
)

#: What replacing the part is taken to do, for the notes.
REPLACED = (
    f"{WHEN_DONE}; a planned replacement takes no time on the part's clock."
)

#: What an inspection for a warning is taken to do, for the notes.
INSPECTED = (
    f"{WHEN_DONE}; a replacement takes no time, and an inspection at the "
    "start can find the warning of the part in then.",
    "The warning shows the P-F interval before the failure on the part's "
    "clock (operating time), and every inspection while it shows finds it "
    "with the same chance.",
)


def once_an_instant(times: np.ndarray, window: float):
    """The distinct times on the part's clock the task is done at (within
    the window), and the first of the task's times at each: times with no
    running between them are one time for the part, the first doing what
    there is to do."""
    return np.unique(np.minimum(times, window), return_index=True)


def on_the_clock(usage, unit: str, done_s: np.ndarray) -> np.ndarray:
    """The part's clock (what its meter has run since the forecast's start,
    in ``unit``) at each time a task is done, ``done_s`` seconds from the
    forecast's start."""
    meter, scale = usage.reading(unit)
    base = usage._at_s(meter, usage._start_s)
    times = (usage._at_s(meter, usage._start_s + done_s) - base) / scale
    return np.maximum(np.asarray(times, float).reshape(done_s.shape), 0.0)
