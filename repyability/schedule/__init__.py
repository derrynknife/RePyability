"""Schedules: which dates a rule gives, and when tasks fall due on them.

RePyability computes; Reliafy (or any caller) records. This module takes
dates, rules and plain data from the caller and returns plain data: it
never reads the clock, stores anything or knows a workspace. Dates are
whole local dates, and every period asked about includes both of its
ends.

- ``Recurrence``: which dates (every so many days, weeks, months or
  years; named weekdays; a day or weekday of the month; a pattern in a
  named month each year; given dates), with a ``Season``, exclusions and
  moves.
- ``Task``: when a task falls due by its rule (and a second limit,
  whichever comes first), at its visits; ``work_by_period`` sums the
  work by calendar period.
- ``DutyPlan``: how equipment runs (``Runs``, ``Shifts``, ``Roster``,
  ``Rate``, ``Continuous``; a background and specific parts on top), in
  the site's time zone; its ``forecast`` is a ``UsageForecast``, the map
  between moments and meter readings both ways, which puts a ``Usage``
  limit ("every 2,000 operating hours") on dates.
- ``failures_by_period`` and ``events_by_period``: a part's failures and
  cost, or a ``RepairableRBD``'s events, by calendar period, through the
  map (the existing model-time methods, labelled with dates);
  ``shutdown_spec`` puts shuts on dates on a diagram, and
  ``Opportunity.from_recurrence`` lays them on a part's model time.
- ``task_value``: what a task is worth against not doing it (with
  ``Replaces(part)``: block replacement on its dates against running to
  failure; with ``Finds(device, ...)``: tests of a hidden failure on its
  dates against never testing; with ``Inspects(part, pf_interval=)``:
  inspections for a warning on its dates against running to failure; with
  ``Services(plan, effect=)``: a service, by default an accepted cost with no
  effect on the life; one that keeps the unit on its life, with a
  ``HazardRatio`` while it is overdue; or with a stated ``Restoration`` or
  fitted ``Condition``, simulated), by calendar period, as present values
  with a ``discount``.
- ``Package`` and ``Strategy``: packages of tasks done together on one
  visit, and what happens when visits of different packages meet (a
  bigger visit covers a smaller one); ``Strategy.visits`` gives the stops,
  their costs, hours and downtime, against each package on its own.
- ``best_packages``: which tasks to do together, and how often: of the
  packages offered, those with the least cost or downtime over a period,
  each ``TaskChoice`` saying where a task may go and what it does.

``README.md`` in this package records the use cases, the question each
answers and how it is solved.
"""

from repyability.schedule._calendar import CalendarContext
from repyability.schedule._changes import Change
from repyability.schedule._does import Finds, Inspects, Replaces
from repyability.schedule._duty import (
    Continuous,
    DutyPlan,
    Rate,
    Roster,
    Runs,
    Shifts,
)
from repyability.schedule._forecast import (
    EventsByPeriod,
    FailuresByPeriod,
    events_by_period,
    failures_by_period,
    shutdown_spec,
)
from repyability.schedule._package_search import (
    BestPackages,
    TaskChoice,
    best_packages,
)
from repyability.schedule._packages import (
    Alignment,
    Package,
    PackageSummary,
    PackageTask,
    PairAlignment,
    Stop,
    Strategy,
    StrategyByPeriod,
    StrategyTotals,
    StrategyVisits,
    Visit,
)
from repyability.schedule._recurrence import (
    Recurrence,
    RecurrenceNotes,
    Season,
)
from repyability.schedule._service import Condition, HazardRatio, Services
from repyability.schedule._task import (
    LongRunValue,
    Task,
    TaskDue,
    WorkByPeriod,
    work_by_period,
)
from repyability.schedule._usage import (
    Crossing,
    DutySchedule,
    PeriodUsage,
    Readings,
    Stretch,
    Usage,
    UsageDue,
    UsageForecast,
)
from repyability.schedule._value import TaskValue, task_value

__all__ = [
    "CalendarContext",
    "Continuous",
    "Crossing",
    "DutyPlan",
    "DutySchedule",
    "EventsByPeriod",
    "FailuresByPeriod",
    "PeriodUsage",
    "Rate",
    "Readings",
    "Roster",
    "Runs",
    "Shifts",
    "Stretch",
    "Usage",
    "UsageDue",
    "UsageForecast",
    "Recurrence",
    "RecurrenceNotes",
    "Season",
    "Task",
    "TaskDue",
    "LongRunValue",
    "Package",
    "Alignment",
    "BestPackages",
    "Change",
    "PackageSummary",
    "PackageTask",
    "PairAlignment",
    "Stop",
    "Strategy",
    "StrategyByPeriod",
    "StrategyTotals",
    "StrategyVisits",
    "TaskChoice",
    "Visit",
    "best_packages",
    "Condition",
    "Finds",
    "HazardRatio",
    "Inspects",
    "Replaces",
    "Services",
    "TaskValue",
    "WorkByPeriod",
    "work_by_period",
    "events_by_period",
    "failures_by_period",
    "shutdown_spec",
    "task_value",
]
