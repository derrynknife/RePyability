"""Tasks on dates: when a ``Task`` falls due in a period (``TaskDue``),
and the work in each calendar period (``work_by_period``).

A task has one limit or more, whichever comes first: ``every=`` and
``also=``. Each is a ``Recurrence``, or a limit by use (so many operating
hours), which plugs into the same loop through ``_Limit`` below.

**When the task is done.** A forecast has to assume it. Here a task is
done on its due date, or, with ``visits=``, at the first visit on or
after it. Then:

- a limit that **resets** (by default an interval, ``Recurrence.every``)
  counts again from when the task was done;
- a **fixed** limit (a weekday pattern, a yearly date, given dates) keeps
  its own dates; its next is the first after the task was done.

``resets=`` overrides the default for every limit, and the result says
which applied: ``"window"`` and ``"due"`` choose between the two each time, by
where the work was done in its window (``_windows``).

``_Clock`` is a task's due points one after another, told when each was done:
the one clock of tasks and of packages (``_packages``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from repyability.schedule import _discount, _windows
from repyability.schedule._changes import Change, _At, _Changes
from repyability.schedule._meters import (
    period_start,
    positive,
    step_period,
    year_start_month,
)
from repyability.schedule._recurrence import (
    LATEST,
    VERSION,
    Recurrence,
    _date,
    _day_text,
    _is_number,
    _is_whole,
    _one_of,
    _period,
    _plain,
    _ScheduleResult,
)
from repyability.schedule._windows import _Done, _Due, _keeps, _unknown
from repyability.utils.vectors import ROUNDED

#: The periods ``work_by_period`` sums over.
PERIODS = ("day", "week", "month", "quarter", "year")

#: Which of a task's limits it falls due by.
WHICH = ("first", "last")

#: What the next counts from, besides True and False (``resets=``).
RESETS = ("window", "due")

_NUMBERS = (int, float, np.number)

#: The most due dates one call works out, a guard against a rule that
#: never advances.
_MAX_DUES = 1_000_000


def _unused_limit(
    kind: Any, due: "_Due", own: Optional["_Due"], other: str
) -> str:
    """The note on a limit that set none of the dates: when it would have
    been reached, measured from the first date ``other`` ("the other
    limit") set."""
    first = due.moment.date()
    words = f'The limit "{kind.describe()}" set none of the dates'
    if own is None:
        return (
            f"{words}: when the task was first due ({first}, by {other}), "
            "it would not have been reached within the forecast."
        )
    days = (own.moment.date() - first).days
    if days >= 60:
        gap = f"about {days / (365.25 / 12):.1f} months later"
    elif days > 1:
        gap = f"{days} days later"
    else:
        gap = "a day later" if days else "later that day"
    return (
        f"{words}: when the task was first due ({first}, by {other}), it "
        f"would not have been reached until {own.moment.date()}, {gap}."
    )


# ------------------------------------------------------------ the hook


class _BoundLimit(Protocol):
    """A limit bound to one ``Task.due`` call. ``pending`` is the due point
    it is coming to, and ``window`` how far from it its work may be done."""

    pending: Optional[_Due]
    window: _windows._Window

    def begin(self, due: _Due) -> None:
        """The task is first due at ``due``, a point of its own
        (``first_due=``): an interval counts from it."""

    def first(self, last_done: Optional[datetime]) -> Optional[_Due]:
        """The first due point once the task was last done at
        ``last_done`` (None: never recorded, so the first from the
        period's start, which ``bind`` was given)."""

    def after(self, done: _Done, due: _Due) -> Optional[_Due]:
        """The next due point once ``due`` (from whichever limit) was
        done at ``done``."""

    def resume(self, task: "Task") -> Optional[_Due]:
        """The first due point of a task that has been done, where the next
        counts from its due point if it was done in its window."""

    def place(self, due: _Due, done: _Done) -> int:
        """Where work done at ``done`` lies in the window of ``due``, a due
        point of its own: -1 too early, 0 inside, 1 too late."""

    def span(self, due: _Due) -> Tuple[date, date]:
        """The first and last dates in that window."""

    def skip(self) -> Optional[_Due]:
        """The due point after the pending one, which is left out."""

    def restart(self, at: _Done, given: _At, past: int) -> Optional[_Due]:
        """The first due point counting from ``at`` (``given`` by a date,
        readings or both), ``past`` of its times over."""


class _Limit(Protocol):
    """A task's limit. ``Task(every=...)`` and ``also=`` take a
    ``Recurrence`` (made one by ``_as_limit``), or any object with
    ``_task_limit(key, resets)`` returning one of these: ``key`` is
    ``"every"``, ``"also"`` or, for a third limit on, ``"also 2"``,
    ``resets`` the task's ``resets=`` (None for the limit's default). A
    limit by use implements it, and reads
    what it needs (the usage forecast, the reading when last done) from
    the ``context`` that ``Task._due`` passes to ``bind``. Its
    ``to_dict()`` is what ``Task.to_dict`` saves; ``LIMIT_KINDS`` maps its
    ``"kind"`` to a class whose ``from_dict`` gives back the object the
    task was made with."""

    def bind(
        self, task: "Task", start: date, end: date, context: Dict[str, Any]
    ) -> _BoundLimit:
        """The limit for one call of ``task.due(start, end, ...)``."""

    def describe(self) -> str:
        """The limit in plain words."""

    def to_dict(self) -> dict:
        """The limit as plain data, with a ``"kind"``."""

    @property
    def key(self) -> str:
        """What the results call the limit."""

    @property
    def resets(self) -> Any:
        """Whether the limit counts again from when the task is done:
        ``"window"``, only outside its window, or ``"due"``, only too early
        for it."""

    @property
    def meter(self) -> Optional[str]:
        """The meter a limit by use goes by; None for the calendar's."""


#: Saved limits other than a recurrence, by their ``"kind"``: a limit
#: by use registers its class here, so ``Task.from_dict`` reads it.
LIMIT_KINDS: Dict[str, Any] = {}


def _midnight(day: date) -> datetime:
    return datetime.combine(day, time())


def _done_at(day: date, moment: datetime) -> datetime:
    """When a due at ``moment`` is done on ``day``: at its moment on its
    own date (a task by use when the meter reaches its reading, a calendar
    task at midnight), and at the start of a later one (a visit's, or the
    period's start when it was overdue). The one rule for ``Task.due`` and
    whatever values its dates."""
    return moment if day == moment.date() else _midnight(day)


@dataclass(frozen=True)
class _CalendarLimit:
    """A ``Recurrence`` as a task's limit."""

    rule: Recurrence
    key: str
    resets: Any
    meter: Optional[str] = None

    def bind(self, task, start, end, context) -> "_Running":
        return _Running(self, start, task.name)

    def describe(self) -> str:
        return self.rule.describe()

    def to_dict(self) -> dict:
        return self.rule.to_dict()


class _Running:
    """A calendar limit in one ``Task.due`` call, with the anchor it
    counts from now (moved when a resetting limit's task is done off its
    own date)."""

    def __init__(self, limit: _CalendarLimit, start: date, name: str) -> None:
        self.limit, self.start, self.rule = limit, start, limit.rule
        self.name = name
        self.pending: Optional[_Due] = None
        self.window = _windows._Window()

    @property
    def day(self) -> Optional[date]:
        """Its next date."""
        return None if self.pending is None else self.pending.moment.date()

    def _next(self, day: date) -> Optional[_Due]:
        """Its first date after ``day``. (Past its ``until``, it is still the
        one its work is early or late for.)"""
        due, found = self._due(self.rule.after(day)), self.pending
        if found is None and self.rule.until is not None:
            self._due(self.rule._endless.after(day))
        return due

    def _due(self, day: Optional[date]) -> Optional[_Due]:
        self.pending = (
            None if day is None else _Due(_midnight(day), self.limit.key)
        )
        return self.pending

    def place(self, due: _Due, done: _Done) -> int:
        day = due.moment.date()
        return self.window.place(
            day, (done.moment.date() - day).days, None, 0.0
        )

    def span(self, due: _Due) -> Tuple[date, date]:
        day = due.moment.date()
        early, late = self.window.sides(day)
        return day - timedelta(days=early), day + timedelta(days=late)

    def begin(self, due: _Due) -> None:
        self.pending = due
        if self.rule.rule == "every":
            day = due.moment.date()
            try:
                self.rule = self.rule._again_from(day, 1)
            except ValueError as error:
                raise ValueError(
                    f"Task {self.name!r} is first due on "
                    f"{_day_text(day)} (first_due=), and "
                    f"{self.limit.key}= counts from then. {error}"
                ) from None

    def _restart(self, day: date, over: date) -> None:
        """Count the rule again from ``day``, its dates to ``over`` past."""
        if self.limit.resets and self.rule.rule != "on":
            try:
                past = self.rule.number(over) if self.rule.count else 0
                self.rule = self.rule._again_from(day, past)
            except ValueError as error:
                raise ValueError(
                    f"Task {self.name!r} is done on {_day_text(day)}, and "
                    f"{self.limit.key}= counts again from then. {error} Or "
                    "give the task resets=False, to keep to the dates of "
                    "the rule."
                ) from None

    def first(self, last_done: Optional[datetime]) -> Optional[_Due]:
        if last_done is None:
            return self._due(self.rule.on_or_after(self.start))
        self._restart(last_done.date(), last_done.date())
        return self._next(last_done.date())

    def resume(self, task: "Task") -> Optional[_Due]:
        done = None if task.last_done is None else _midnight(task.last_done)
        if task.last_due is None:
            return self.first(done)
        if done is None:
            raise _unknown(self.name, "last_done=, the date, with last_due=")
        due = _Due(_midnight(task.last_due), self.limit.key)
        if self.rule.rule == "every":
            past = self.rule.number(task.last_due) if self.rule.count else 0
            self.rule = self.rule._again_from(task.last_due, past)
        self.pending = due
        return self.after(_Done(done), due)

    def skip(self) -> Optional[_Due]:
        assert self.day is not None
        return self._next(self.day)

    def restart(self, at: _Done, given: _At, past: int) -> Optional[_Due]:
        day = at.moment.date()
        if given.day is None and day < self.start:
            raise ValueError(
                f"{self.name!r} was restarted at a reading its meter had got "
                f"to before {self.start}, and {self.limit.key}= goes by the "
                "calendar: give the date too, restarted=({'hours': ..., "
                "'date': ...}, 1)."
            )
        rule = self.rule.rule
        if rule == "every" or (self.limit.resets and rule != "on"):
            # (Its count is of all its dates, whatever it was at.)
            self.rule = self.limit.rule._again_from(day, past)
        return self._next(day)

    def after(self, at: _Done, due: _Due) -> Optional[_Due]:
        done, mine = at.moment, due.limit == self.limit.key
        if self.day is None:
            if self.limit.resets is not True or self.rule.count is not None:
                return None  # its dates are over
            # (Counted from another day, it may have some in its season.)
            self._restart(done.date(), done.date())
            return self._next(done.date())
        if isinstance(self.limit.resets, str) and _keeps(self, at):
            # On from its due point: the first of its dates still to come.
            return self._next(max(self.day, done.date()))
        if not (mine and due.moment == done):
            # (Its own next date is past too, if it is here.)
            pending = self.day > done.date() and not mine
            over = self.day - timedelta(days=int(pending))
            self._restart(done.date(), over)
        day = done.date()
        if mine and self.rule.rule != "every":
            # (A pattern's date done early is done: the next is after it.)
            day = max(day, due.moment.date())
        return self._next(day)


def _as_limit(value, key: str, resets: Union[bool, str, None]):
    """``every=`` or ``also=`` as a limit."""
    if isinstance(value, Recurrence):
        default = value.rule == "every"
        return _CalendarLimit(
            value, key, default if resets is None else resets
        )
    make = getattr(value, "_task_limit", None)
    if callable(make):
        return make(key, resets)
    raise TypeError(
        f"{key} must be a Recurrence (Recurrence.every(3, 'months', ...), "
        "Recurrence.monthly(...)), or a limit by use (Usage(250, 'hours')); "
        f"got {value!r}."
    )


def _as_limits(every, also, resets: Union[bool, str, None]) -> List[Any]:
    """A task's limits in the order given, ``every=`` first; ``also=`` is
    one limit, or a list of them."""
    more = also if isinstance(also, (list, tuple)) else [also]
    keys = ["also", *(f"also {k}" for k in range(2, len(more) + 1))]
    out = [_as_limit(every, "every", resets)]
    out += [
        _as_limit(value, key, resets)
        for key, value in zip(keys, more)
        if also is not None
    ]
    return out


def _also(value) -> Any:
    """``also=`` as it is kept: None, a limit, or a tuple of several."""
    if isinstance(value, (list, tuple)):
        return tuple(value) if len(value) > 1 else next(iter(value), None)
    return value


def _last_reading(
    value, limits: Sequence[Any], name: str, arg: str = "last_done_reading"
) -> Any:
    """``last_done_reading=`` (or ``arg``) checked against the meters the
    limits go by: a number (the one meter's), or a dict of each meter's."""
    meters = sorted({k.meter for k in limits if k.meter is not None})
    if isinstance(value, Mapping):
        for meter in value:
            if meter not in meters:
                raise ValueError(
                    f"{arg} gives {meter!r}, which no limit of "
                    f"{name!r} goes by ("
                    + (
                        f"they go by {', '.join(map(repr, meters))})."
                        if meters
                        else "they go by the calendar)."
                    )
                )
        return {
            meter: _amount(x, f"{arg}[{meter!r}]", "its reading")
            for meter, x in value.items()
        }
    value = _amount(value, arg, "a meter reading")
    if value and len(meters) > 1:
        raise ValueError(
            f"{name!r} goes by more than one meter "
            f"({', '.join(map(repr, meters))}), and {arg}="
            f"{value:g} is one reading: give each meter's, {arg}={{"
            + ", ".join(f"{m!r}: ..." for m in meters)
            + "}"
            + (
                "."
                if arg != "last_done_reading"
                else ", or last_done=, the date it was last done, to read "
                "them from the usage forecast."
            )
        )
    return value


def _first_due(value, limits: Sequence[Any], name: str) -> Any:
    """``first_due=`` checked: a date, a reading of the one meter the limits
    go by, or ``{meter: reading}``."""
    if value is None:
        return None
    if isinstance(value, (Mapping, *_NUMBERS)):
        reading = value
        if isinstance(value, Mapping):
            if len(value) != 1:
                raise ValueError(
                    "first_due takes one meter and its reading, such as "
                    f"{{'hours': 5000}}; got {value!r}."
                )
            ((meter, reading),) = value.items()
        else:
            meters = {k.meter for k in limits if k.meter is not None}
            if len(meters) != 1:
                raise ValueError(
                    f"first_due={value!r} is a meter reading, and {name!r} "
                    f"goes by {'more than one' if meters else 'no'} meter: "
                    f"say whose, first_due={{'hours': {value!r}}}, or give a "
                    "date."
                )
            (meter,) = meters
        return {meter: positive(reading, "first_due (a meter reading)")}
    return _date(value, "first_due")


def _when_last_done(task) -> str:
    """When a task was last done, for the note that it is overdue."""
    if task.last_done is not None:
        return f"after it was last done ({task.last_done})"
    given = task.last_done_reading
    if given is None:
        return "and never done"
    if not isinstance(given, dict):
        given = {k.meter: given for k in task._limits() if k.meter}
    at = " and ".join(f"{x:,.6g} {meter}" for meter, x in given.items())
    return f"after it was last done (at {at})"


def _rules(limits: Sequence[Any]) -> List[Recurrence]:
    """The recurrence rules among a task's limits."""
    return [k.rule for k in limits if isinstance(k, _CalendarLimit)]


def _forecast_covers(
    limits: Sequence[Any], start: date, end: date, usage
) -> List[str]:
    """The notes on a usage forecast that starts after the period from
    ``start`` to ``end`` does, or ends before it, where a limit goes by
    it."""
    if usage is None or not any(k.meter for k in limits):
        return []
    out = []
    first = usage.start.replace(tzinfo=None)
    if first.date() > start:
        out.append(
            f"The usage forecast starts at {first:%Y-%m-%d %H:%M}, after "
            f"{start}: what the meters read before that is not known, and "
            "what is done before it counts on from the readings there. "
            f"Forecast from {start} to know them."
        )
    over = _midnight(end) + timedelta(days=1)
    last = usage.end.replace(tzinfo=None)
    if last < over:
        out.append(
            f"The usage forecast ends at {last:%Y-%m-%d %H:%M}, before {end} "
            "is over: what falls due by use after that is not counted. "
            f"Forecast to {over.date()} to count it."
        )
    return out


def _visits_end(visits: Optional[Recurrence], due: Optional[date]):
    """The note on a task that falls due on ``due`` with none of its
    visits left (``due`` None: it does not)."""
    if visits is None or due is None:
        return []
    return [
        f"Due on {due}, and the visits end on {visits._last_date}: not "
        "counted, nor anything due after it."
    ]


def _describe_limits(task: "Task") -> str:
    """A task's limits in words, whichever comes first (or last), when it is
    first due and the most there may be between two."""
    *others, text = [limit.describe() for limit in task._limits()]
    if others:
        text = (
            f"{', '.join(others)}, {'and' if task.which == 'last' else 'or'} "
            f"{text}, whichever comes {task.which}"
        )
    first = task.first_due
    if isinstance(first, Mapping):
        ((meter, reading),) = first.items()
        text += f"; first due at {reading:,.6g} {meter}"
    elif first is not None:
        text += f"; first due on {_day_text(first)}"
    if task.limit:
        text += f"; at most {_windows.describe_most(task.limit)} apart"
    return text


# ------------------------------------------------------------ the clock


class _Clock:
    """A task's (or a package's) due points in one call, told when each was
    done. ``who`` is what an error calls it."""

    def __init__(
        self,
        task: "Task",
        start: date,
        end: date,
        context: Dict[str, Any],
        who: str = "",
        changes: Optional[_Changes] = None,
    ) -> None:
        self.task, self.start = task, start
        #: What its visits have met, and what became of each.
        self.met: Optional[_Changes] = None
        self.restart: Optional[_Done] = None
        self.changes: List[Change] = []
        self.dues: List[_Due] = []
        self.kinds = task._limits()
        self.limits = [k.bind(task, start, end, context) for k in self.kinds]
        for kind, limit in zip(self.kinds, self.limits):
            limit.window = task._windows()[kind.key]
        self.forecast: Any = context.get("usage")
        by_use = any(limit.window.by_use for limit in self.limits)
        if getattr(self.forecast, "_lost", None) is not None and (
            by_use or any(not isinstance(x, tuple) for x in task.limit)
        ):
            raise NotImplementedError(
                f"{task.name!r} has a window or a limit= by use, which is not "
                "worked out where whole runs are lost (lost='runs'): give "
                "days, or count the running as an expected value "
                "(lost='hours')."
            )
        if task.last_done is not None and task.last_done > end:
            raise ValueError(
                f"last_done{who} ({task.last_done}) is after the period ends "
                f"({end})."
            )
        #: When it was last done (None: not known).
        self.last: Optional[datetime] = (
            None if task.last_done is None else _midnight(task.last_done)
        )
        #: The number of the pending due point, from 1.
        self.number = 1
        self.previous: Optional[Tuple[Any, ...]] = None
        #: The first due point, where it is one of the task's own, till done.
        self.own: Optional[_Due] = None
        self.nexts: List[Optional[_Due]]
        #: What each meter of its ``limit=`` read when it was last done.
        self.read = self._last_read()
        if not task._starts():
            judged = isinstance(task.resets, str) and task._was_done()
            self.nexts = [
                (
                    limit.resume(task)
                    if judged and kind.resets
                    else limit.first(self.last)
                )
                for kind, limit in zip(self.kinds, self.limits)
            ]
        else:
            self.nexts = [None] * len(self.limits)
            self._begin(task.first_due, start, end, context)
        self.met = changes
        if changes is not None and changes.restart is not None:
            self.restart = changes.restart.done(
                self.forecast, start, f"The restart of {task.name!r}"
            )

    def _begin(self, first, start: date, end: date, context) -> None:
        """Start at the task's own first due point. The dates from a first
        date before the period are taken as done when due, as those of a rule
        are."""
        if isinstance(first, Mapping):
            from repyability.schedule._usage import Usage

            ((meter, reading),) = first.items()
            at: Any = Usage.at(reading, meter)._task_limit("every", None)
            self.own = at.bind(self.task, start, end, context).first(None)
        else:
            self.own = _Due(_midnight(first), "every")
        if self.own is None:
            return
        for limit in self.limits:
            limit.begin(self.own)
        self.nexts = [limit.pending for limit in self.limits]
        if isinstance(first, Mapping):
            return
        due = self.pending()
        while due is not None and due.moment.date() < start:
            self.done(due, _Done(due.moment), due.moment)
            due = self.pending()

    def _last_read(self) -> Dict[str, Optional[float]]:
        """What each meter of the task's ``limit=`` read when it was last
        done; None where that is not known, or it never was."""
        given, last = self.task.last_done_reading, self.last
        out: Dict[str, Optional[float]] = {}
        for one in self.task.limit:
            if isinstance(one, tuple):
                continue
            if self.forecast is None or one.meter not in self.forecast.meters:
                raise ValueError(
                    f"limit= of {self.task.name!r} goes by {one.meter!r}: "
                    "give usage=, a forecast that has that meter."
                )
            meters = {k.meter for k in self.kinds if k.meter is not None}
            if isinstance(given, Mapping):
                reading = given.get(one.meter)
            else:
                reading = given if meters <= {one.meter} else None
            if reading is None and last is not None:
                reading = self.forecast.at(last)[one.meter]
            out[one.meter] = reading
        return out

    def limit_of(self, due: _Due) -> _BoundLimit:
        """The limit that set ``due``."""
        return self.limits[[k.key for k in self.kinds].index(due.limit)]

    def past(self, done: _Done) -> bool:
        """Whether work done at ``done`` is past the most there may be since
        it was last done (``limit=``)."""
        for one in self.task.limit:
            if isinstance(one, tuple):
                if self.last is None:
                    continue
                last = _windows.last_day(self.last.date(), one)
                if done.moment.date() > last:
                    return True
                continue
            read = self.read[one.meter]
            if read is None:
                continue
            now = self._read_at(one.meter, done)
            if now is not None and (
                now - read > one.amount + ROUNDED * abs(now)
            ):
                return True
        return False

    def _read_at(self, meter: str, done: _Done) -> Optional[float]:
        """What ``meter`` read at ``done`` (on the day the forecast starts,
        at its start for before it); None outside the forecast."""
        first = self.forecast.start.replace(tzinfo=None)
        if done.moment.date() == first.date():
            done = replace(done, moment=max(done.moment, first))
        if first <= done.moment <= self.forecast.end.replace(tzinfo=None):
            return self.forecast._read_when(meter, done)
        return None

    def pending(self) -> Optional[_Due]:
        """The next due point; None when the clock gives no more. A restart
        is applied as the first due point on or after it comes, or at once
        where it is before the period."""
        due = self._next()
        at = self.restart
        if at is not None:
            now = _midnight(self.start)
            if due is None or at.moment <= max(due.moment, now):
                self._restart(at)
                then = self._next()
                self.changes.append(
                    Change(
                        "restarted",
                        None if due is None else due.moment.date(),
                        None if due is None else due.reading,
                        None if then is None else then.moment.date(),
                    )
                )
                return then
        return due

    def _restart(self, at: _Done) -> None:
        """Count every limit from ``at``, its next visit the number given."""
        assert self.met is not None and self.met.restart is not None
        given, self.number = self.met.restart, self.met.number
        self.restart = self.own = self.previous = None
        # (A reading passed before the period does not say when.)
        known = given.day is not None or at.moment.date() >= self.start
        self.last = at.moment if known else None
        read = dict(given.readings)
        for meter in self.read:
            self.read[meter] = read.get(meter, self._read_at(meter, at))
        self.nexts = [
            limit.restart(at, given, self.number - 1) for limit in self.limits
        ]

    def move(self, due: _Due) -> Tuple[str, Optional[_Done]]:
        """What the visit due at ``due`` has met: ``"deferred"``, with when
        it is done; ``"skipped"``; or nothing, ``""``."""
        self.dues.append(due)
        found = None if self.met is None else self.met.take(due)
        if found is None:
            return "", None
        day, (_, to) = due.moment.date(), found
        at = None
        if to is not None:
            whose = f"The visit of {self.task.name!r} due on {day}, deferred,"
            at = to.done(self.forecast, self.start, whose)
            if at.moment.date() < day:
                raise ValueError(
                    f"{whose} goes to {at.moment.date()}, which is sooner: a "
                    "visit is deferred to a later date or reading."
                )
            if at.moment.date() < self.start:
                at = _Done(_midnight(self.start))  # still to do: overdue
            elif at.moment < due.moment:
                at = _Done(due.moment)  # that day, when it falls due
        status = "skipped" if at is None else "deferred"
        moved = None if at is None else at.moment.date()
        self.changes.append(Change(status, day, due.reading, moved))
        return status, at

    def skip(self, due: _Due) -> None:
        """The visit due at ``due`` is left out: the limits that were due by
        that day go on to their next points after it, and nothing is done."""
        self.own = self.previous = None
        self.number += 1
        day = due.moment.date()

        def by_then(n: Optional[_Due]) -> bool:
            return n is not None and (
                n.moment < due.moment
                or (n.reading is None and n.moment.date() <= day)
            )

        for k, limit in enumerate(self.limits):
            n, own = self.nexts[k], limit.pending
            if own is not None and own.moment.date() <= day:
                n = limit.skip()
                while by_then(n):
                    n = limit.skip()
            self.nexts[k] = n

    def _next(self) -> Optional[_Due]:
        if self.own is not None:
            return self.own
        found = [n for n in self.nexts if n is not None]
        if not found or (self.task.which == "last" and None in self.nexts):
            return None
        if self.task.which == "last":
            return max(found, key=lambda n: (n.moment, n.limit == "every"))
        return min(found, key=lambda n: (n.moment, n.limit != "every"))

    def done(self, due: _Due, at: _Done, kept: datetime) -> None:
        """What fell due at ``due`` was done at ``at``: each limit counts
        on, one that counts again from when the task was last done (``at``,
        or the time before where that was later), one that keeps its own
        points from ``kept``."""
        done = at.moment
        this = (due.limit, due.moment, due.reading, done)
        if this == self.previous:
            # A limit that gives the same due again would give it for ever:
            # an error in RePyability, not in the task.
            raise RuntimeError(
                f"{self.task.name!r} fell due on {due.moment} ({due.limit}, "
                f"{due.reading!r}) and was done at {done} twice: please "
                "report it, with the task and the forecast."
            )
        self.previous, self.own = this, None
        self.number += 1
        if self.last is not None and self.last > done:
            at = _Done(self.last)
        else:
            self.last = done
            for meter in self.read:
                self.read[meter] = self._read_at(meter, at)
        self.nexts = [
            limit.after(at if kind.resets else _Done(kept), due)
            for kind, limit in zip(self.kinds, self.limits)
        ]

    def notes(self, end: date) -> List[str]:
        """What was taken of a first date before the period, and of visits
        put off or left out that did not fall due in it."""
        out = (
            []
            if self.met is None
            else self.met.left(self.start, end, self.dues)
        )
        first = self.task.first_due
        if not self.task._starts() or isinstance(first, Mapping):
            return out
        if first >= self.start:
            return out
        return out + [
            f"First due on {first}, before the period: what fell due from "
            f"then to {self.start} is taken as done when it was due (give "
            "last_done= where it was not)."
        ]


# ------------------------------------------------------------ results


@dataclass(frozen=True)
class TaskDue(_ScheduleResult):
    """When a ``Task`` falls due in a period: returned by its ``due``.

    Attributes
    ----------
    task : str
        The task's name.
    start, end : datetime.date
        The period's first and last dates, both included.
    dates : tuple of datetime.date
        The dates the task falls due, in order. The first is before
        ``start`` when the task was already overdue then (see
        ``overdue``).
    limits : tuple of str
        Which limit set each date: ``"every"``, ``"also"``, or ``"also 2"``
        and on for the further limits of a list.
    done : tuple of datetime.date
        When each is assumed done: its date, or the visit it waits for
        (``visits=``); an overdue one at ``start``. Done on its own date
        (a visit's day included), it is done at its moment (a task by
        use when the meter reaches its reading); on a later date, at
        that date's start.
    late : tuple of int
        The days each is done after its date (0 when done on it).
    on_time : tuple of bool
        Whether each is done within the task's ``tolerance`` of its date.
    past_limit : tuple of bool
        Whether each is done past the task's ``limit``, the most there may be
        since it was last done.
    overdue : bool
        Whether the task was overdue at ``start``: due after it was last
        done and before ``start``. It is then the first entry, done at
        ``start``.
    count : int
        How many times it is done in the period.
    cost : float or None
        The cost each time times ``count``; None if the task has no cost.
    hours : float or None
        The duration each time times ``count``; None if the task has no
        duration.
    resets : bool or str
        Whether the interval counts again from when the task is done
        (else the limits keep their own dates): ``"window"`` or ``"due"`` as
        the task has it.
    moments : tuple of datetime.datetime
        When each falls due, to the minute: a calendar limit's at
        midnight, a limit by use's when the meter reaches its reading.
    readings : tuple of float or None
        The meter reading each limit by use falls due at (None for a
        calendar limit's).
    stops_after : tuple of datetime.datetime or None
        For a limit by use due mid-run, when the equipment next stops
        (where it could be done without stopping a run; it is taken as
        done at its moment); None otherwise.
    notes : tuple of str
        Plain words on what the rules left out or moved in the period
        (months with no fifth Saturday, excluded dates), and on the
        assumptions made.
    discount : float or None
        The yearly discount rate given (``due(..., discount=0.07)``);
        None when none was.
    npv : float or None
        With a discount and a cost: what the period's costs are worth on
        ``start``, each discounted from the date it is done, ``cost / (1
        + discount) ** years`` with a year of 365.25 days.
    eac : float or None
        The equivalent annual cost: the steady cost a year over the
        period worth ``npv`` (``cost`` over the period's years at a
        discount of 0).
    unvisited : datetime.date or None
        The first date it falls due with no visit left to do it at, where
        the visits (``visits=``) end: it is not counted, nor anything due
        after it. None otherwise.
    changes : tuple of Change
        What became of each time that was put off or left out, and of a
        restart, in the period: its status, when it was due and the date it
        moved to. One left out is in none of the lists above.
    """

    task: str
    start: date
    end: date
    dates: Tuple[date, ...]
    limits: Tuple[str, ...]
    done: Tuple[date, ...]
    late: Tuple[int, ...]
    on_time: Tuple[bool, ...]
    overdue: bool
    count: int
    cost: Optional[float]
    hours: Optional[float]
    resets: Union[bool, str]
    notes: Tuple[str, ...]
    moments: Tuple[datetime, ...] = ()
    readings: Tuple[Optional[float], ...] = ()
    stops_after: Tuple[Optional[datetime], ...] = ()
    discount: Optional[float] = None
    npv: Optional[float] = None
    eac: Optional[float] = None
    unvisited: Optional[date] = None
    past_limit: Tuple[bool, ...] = ()
    changes: Tuple[Change, ...] = ()


@dataclass(frozen=True)
class LongRunValue(_ScheduleResult):
    """What a task repeating for ever is worth now: returned by
    ``Task.long_run_value``.

    Attributes
    ----------
    task : str
        The task's name.
    start : datetime.date
        The date the costs are discounted to; the dates from it count.
    discount : float
        The yearly discount rate.
    npv : float
        The present value on ``start`` of the task's cost every time it
        is done, for ever.
    eac : float
        The equivalent annual cost: the steady cost a year, for ever,
        worth ``npv`` (``npv * ln(1 + discount)``).
    method : str
        ``"closed form"`` (a plain interval of days or weeks: a geometric
        sum, exact) or ``"summed"`` (any other task: its dates to
        ``summed_to``, one by one).
    precision : float
        The most the dates left out can add to ``npv``: 0 for a closed
        form; for a sum, what a task done every day after ``summed_to``
        would add, which no task exceeds.
    summed_to : datetime.date or None
        The last date summed to (None for a closed form).
    count : int or None
        How many times the task is done to ``summed_to`` (None for a
        closed form).
    notes : tuple of str
        What was assumed.
    """

    task: str
    start: date
    discount: float
    npv: float
    eac: float
    method: str
    precision: float
    summed_to: Optional[date]
    count: Optional[int]
    notes: Tuple[str, ...]


@dataclass(frozen=True)
class WorkByPeriod(_ScheduleResult):
    """The work tasks need in each calendar period: returned by
    ``work_by_period``.

    Attributes
    ----------
    period : str
        ``"day"``, ``"week"`` (Monday to Sunday), ``"month"``,
        ``"quarter"`` or ``"year"``.
    starts, ends : tuple of datetime.date
        Each period's first and last dates, both included; the first and
        last periods are cut to the dates asked for.
    count : tuple of int
        How many tasks are done in each period (by the date each is
        done).
    hours : tuple of float
        Their durations summed, of the tasks that have one.
    cost : tuple of float
        Their costs summed, of the tasks that have one.
    by_task : dict
        Each task's count in each period, by name.
    tasks : tuple of tuple of (str, datetime.date)
        The tasks done in each period, with the date each is done.
    no_hours, no_cost : tuple of str
        The tasks with no duration (or no cost), left out of ``hours``
        (or ``cost``), so a total is not taken for all the work.
    discount : float or None
        The yearly discount rate given; None when none was.
    npv : tuple of float or None
        With a discount: what each period's ``cost`` is worth on the
        first date, each task discounted from the date it is done.
    total_npv : float or None
        The periods' ``npv`` summed.
    eac : float or None
        The equivalent annual cost: the steady cost a year over the dates
        asked for worth ``total_npv``.
    notes : tuple of str
        What the present values assumed, which usage forecasts end before
        the dates asked for do, and which tasks have no visit left.
    """

    period: str
    starts: Tuple[date, ...]
    ends: Tuple[date, ...]
    count: Tuple[int, ...]
    hours: Tuple[float, ...]
    cost: Tuple[float, ...]
    by_task: Dict[str, Tuple[int, ...]]
    tasks: Tuple[Tuple[Tuple[str, date], ...], ...]
    no_hours: Tuple[str, ...]
    no_cost: Tuple[str, ...]
    discount: Optional[float] = None
    npv: Optional[Tuple[float, ...]] = None
    total_npv: Optional[float] = None
    eac: Optional[float] = None
    notes: Tuple[str, ...] = ()


# ------------------------------------------------------------ task

#: The years a long-run sum first runs to, before it is known how far it
#: must go.
_FIRST_YEARS = 25.0


def _years(start: date, end: date) -> float:
    """The length in years of a period that includes both its dates."""
    return ((end - start).days + 1) / _discount.DAYS_A_YEAR


def _present_value(
    cost: float, discount: float, start: date, done: Sequence[date]
) -> float:
    """What ``cost`` on each date of ``done`` is worth on ``start``."""
    return math.fsum(
        cost * _discount.factor_on(discount, start, day) for day in done
    )


def _amount(value, name: str, what: str) -> Optional[float]:
    if value is None:
        return None
    if not (_is_number(value) and float(value) >= 0.0):
        raise ValueError(
            f"{name} must be a number, at least 0 ({what}), or None; got "
            f"{value!r}."
        )
    return float(value)


@dataclass(frozen=True, init=False, eq=True)
class Task:
    """A task that falls due by the calendar or by use: every so many
    days, weeks, months or years, on a pattern of dates, or every so many
    running hours or starts; with further limits, whichever comes first.

    Parameters
    ----------
    name : str
        What the task is called.
    every : Recurrence or Usage
        When it falls due. An interval (``Recurrence.every``) counts from
        when the task was last done; a pattern (``weekly``, ``monthly``,
        ``yearly``, ``on``) keeps its own dates (see ``resets``); a limit
        by use (``Usage(250, "hours")``) counts on its meter, or falls at
        given readings of it, each once (``Usage.at([500, 2000])``).
    also : Recurrence or Usage, or a list of them, optional
        A second limit, or more: the task falls due by whichever comes
        first (see ``which``); once it is done, a resetting limit counts
        again from then (see ``resets``).
    which : {"first", "last"}, optional
        With more than one limit, whether it falls due by whichever comes
        first (the default) or whichever comes last: 500 hours and 6 months,
        both past.
    first_due : datetime.date, str, float or dict, optional
        When a task not yet done is first due, whatever its limits say: a
        date, or a meter reading (``5000``; ``{"hours": 5000}`` where they go
        by no meter or by several). Then the rule: an interval counts from
        it, and a pattern keeps its own dates. Once ``last_done=`` (or a
        ``last_done_reading=`` above 0) is given, the rule alone counts.
    last_done : datetime.date or str, optional
        When it was last done. Without it, the first due date is the
        rule's first on or after the period's start. With it, a due date
        before the period's start means the task is overdue.
    tolerance : int, Usage, str, tuple or dict, optional
        Its window: how far from its due point the task may be done and still
        be on time, by default 0. Whole days, an amount of use
        (``Usage(10, "hours")``) or a share of the interval, rounded down
        (``"10%"``), either side; two of them, early and late,
        ``(Usage(10, "hours"), Usage(30, "hours"))``; or each limit's own, by
        the names of the results: ``{"every": "10%", "also": 14}``.
    limit : int, tuple, Usage or list, optional
        The most there may be since it was last done: whole days, a number
        of ``"days"``, ``"weeks"``, ``"months"`` or ``"years"`` (``(13,
        "months")``), an amount of use, or a list of them. It moves nothing:
        a time done past it is reported (``past_limit``), late or not.
    visits : Recurrence, optional
        When the work is done (a weekly crew visit): each due date waits
        for the first visit on or after it. Due on a visit's day, it is
        done when it falls due (a task by use at its moment); due before
        a visit, at the visit's start.
    cost : float, optional
        What it costs each time, at least 0; None (the default) when not
        given, so a cost never given is not taken as free.
    duration : float, optional
        The hours of work each time, at least 0; None when not given.
    resets : bool or str, optional
        Whether a limit counts again from when the task is done. By
        default an interval does and a pattern does not (and a limit by
        use, ``Usage``, does). ``"window"``: from its due point when the task
        is done inside its ``tolerance``, and from when it is done outside
        it. ``"due"``: from its due point however late it is done (work the
        law requires), and from when it is done only if that is too early.
    last_done_reading : float or dict, optional
        The meter reading when the task was last done, for a limit by use
        (``every=Usage(2000, "hours")``); with limits on more than one
        meter, each one's: ``{"hours": 11_990, "starts": 922}``. A meter
        not given is read at ``last_done`` from the usage forecast. 0 for
        a task never done; leave both out where its limit has a ``first``
        reading (``Usage(250, "hours", first=50)``) or given ones.
    last_due : datetime.date or str, optional
        With ``resets="window"`` or ``"due"``, the date it was due when it
        was last done, for a limit by the calendar.
    last_due_reading : float or dict, optional
        And the meter reading it was due at, for a limit by use, as
        ``last_done_reading``. A limit whose own is not given counts from
        when the task was done.

    Examples
    --------
    A weekly task first done on Wednesday 15 July 2026, $250 a time:

    >>> from repyability.schedule import Recurrence, Task
    >>> conveyor = Task(
    ...     "inspect conveyor",
    ...     every=Recurrence.every(1, "weeks", "2026-07-15"),
    ...     cost=250.0,
    ... )
    >>> due = conveyor.due("2026-10-11", "2026-12-31")
    >>> due.count, due.cost
    (12, 3000.0)
    >>> str(due.dates[0]), str(due.dates[-1])
    ('2026-10-14', '2026-12-30')

    A service every 250 running hours, 30 starts or 6 months, whichever
    comes first:

    >>> from repyability.schedule import Usage
    >>> Task(
    ...     "change oil",
    ...     every=Usage(250, "hours"),
    ...     also=[
    ...         Usage(30, "starts"),
    ...         Recurrence.every(6, "months", "2026-12-01"),
    ...     ],
    ...     last_done_reading={"hours": 11_990, "starts": 922},
    ... ).describe()  # doctest: +NORMALIZE_WHITESPACE
    'change oil: every 250 hours, every 30 starts, or every 6 months from
    1 Dec 2026, whichever comes first'
    """

    name: str
    every: Any
    also: Any
    which: str
    first_due: Any = field(hash=False)
    last_done: Optional[date]
    tolerance: Any = field(hash=False)
    limit: Tuple[Any, ...]
    visits: Optional[Recurrence]
    cost: Optional[float]
    duration: Optional[float]
    resets: Union[bool, str, None]
    last_done_reading: Any = field(hash=False)
    last_due: Optional[date]
    last_due_reading: Any = field(hash=False)

    def __init__(
        self,
        name: str,
        *,
        every,
        also=None,
        which="first",
        first_due=None,
        last_done=None,
        tolerance=0,
        limit=None,
        visits=None,
        cost=None,
        duration=None,
        resets=None,
        last_done_reading=None,
        last_due=None,
        last_due_reading=None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"name must be text, not empty; got {name!r}.")
        if not (
            resets is None
            or isinstance(resets, bool)
            or (isinstance(resets, str) and resets in RESETS)
        ):
            raise TypeError(
                "resets must be True, False, None, 'window' or 'due'; got "
                f"{resets!r}."
            )
        window = _windows.given(tolerance, "tolerance")
        if visits is not None and not isinstance(visits, Recurrence):
            raise TypeError(
                "visits must be a Recurrence (when the work is done, such "
                f"as Recurrence.weekly('Tue')); got {visits!r}."
            )
        _one_of("which", which, WHICH)
        limits = _as_limits(every, also, resets)  # checks them
        if which == "last" and len(limits) == 1:
            raise ValueError(
                "which='last' is for a task with two limits or more: give "
                "also=, or leave which out."
            )
        first_due = _first_due(first_due, limits, name)
        if first_due is not None and getattr(every, "first", None):
            raise ValueError(
                "first_due= and the first= of every= both say when the task "
                "is first due: give one of them."
            )
        values = dict(
            name=name,
            every=every,
            also=_also(also),
            which=which,
            first_due=first_due,
            last_done=(
                None if last_done is None else _date(last_done, "last_done")
            ),
            tolerance=int(tolerance) if _is_whole(tolerance) else window,
            limit=_windows.most(limit),
            visits=visits,
            cost=_amount(cost, "cost", "in your currency"),
            duration=_amount(duration, "duration", "hours of work"),
            resets=resets,
            last_done_reading=_last_reading(last_done_reading, limits, name),
            last_due=None if last_due is None else _date(last_due, "last_due"),
            last_due_reading=_last_reading(
                last_due_reading, limits, name, "last_due_reading"
            ),
        )
        for key, value in values.items():
            object.__setattr__(self, key, value)
        self._windows()  # checks them
        self._check_judged(limits)

    def _check_judged(self, limits: Sequence[Any]) -> None:
        """Refuse a task whose next counts from its due point, if it was done
        in its window, that does not say what it was due at."""
        if not isinstance(self.resets, str) or not self._was_done():
            return
        judged = [k for k in limits if k.resets]
        if not judged or any(
            (self.last_due if k.meter is None else self._read_due(k.meter))
            is not None
            for k in judged
        ):
            return
        args = []
        if any(k.meter is None for k in judged):
            args.append("last_due=, the date")
        if any(k.meter for k in judged):
            args.append("last_due_reading=, the meter reading")
        raise ValueError(
            f"With resets={self.resets!r}, what {self.name!r} was due at when "
            "it was last done says what the next one counts from: give "
            f"{' or '.join(args)} (when it was done, if it was done just "
            "then)."
        )

    def _was_done(self) -> bool:
        """Whether it says it has been done."""
        given = self.last_done_reading
        read = given.values() if isinstance(given, Mapping) else [given]
        return self.last_done is not None or any(read)

    def _read_due(self, meter: str) -> Optional[float]:
        """What ``meter`` read when it was due the last time."""
        given = self.last_due_reading
        return given.get(meter) if isinstance(given, Mapping) else given

    def _windows(self) -> Dict[str, _windows._Window]:
        """Each limit's window, by its key."""
        value = _windows.given(self.tolerance, "tolerance")
        return _windows.of_each(value, self._limits(), "tolerance")

    def _limits(self) -> List[Any]:
        return _as_limits(self.every, self.also, self.resets)

    def _starts(self) -> bool:
        """Whether its next due point is its ``first_due``: it has one, and
        was never done."""
        return self.first_due is not None and not self._was_done()

    def describe(self) -> str:
        """The task's schedule in plain words.

        Returns
        -------
        str
        """
        text = f"{self.name}: {_describe_limits(self)}"
        if not _is_whole(self.tolerance):
            text += f"; {_windows.describe(self.tolerance)}"
        if self.visits is not None:
            text += f"; done at the visits ({self.visits.describe()})"
        return text

    def due(
        self,
        start,
        end,
        usage=None,
        *,
        discount=None,
        escalation=None,
        deferred=None,
        skipped=None,
        restarted=None,
    ) -> TaskDue:
        """When the task falls due from ``start`` to ``end``, **both
        included**, assuming each time is done on its due date (or at its
        visit).

        Parameters
        ----------
        start, end : datetime.date or str
            The first and last dates of the period.
        usage : UsageForecast, optional
            The map from dates to meter readings
            ([`DutyPlan.forecast`][repyability.schedule.DutyPlan.forecast]),
            which a limit by use (``Usage``) needs; it should cover the
            period.
        discount : float, optional
            A yearly discount rate (0.07 for 7% a year): the result then
            has ``npv``, the costs' present value on ``start``, each
            discounted from the date it is done, and ``eac``. By default
            None: no present value.
        escalation : float, optional
            With ``discount``, the effective yearly rate every cost
            escalates at from its price today (0.03 for 3% a year): the
            present values (and ``eac``) take each cost grown to when it
            falls, at the net yearly rate ``(1 + discount) / (1 + escalation)
            - 1``. By default None: today's prices.
        deferred : dict, optional
            The times put off, each to a later date or reading, by when it
            was due (a date, or for a limit by use its reading, to within
            half a unit):
            ``{"2027-06-23": "2027-07-10"}``, or a list of such pairs. What
            follows counts from when it is done (see ``resets``).
        skipped : sequence, optional
            The times left out, by when each was due: ``["2027-09-23"]``. What
            follows counts on from that.
        restarted : datetime.date, str, float, dict or tuple, optional
            A date or a reading the task counts from again, whatever was due:
            ``"2027-04-01"``, ``10_400`` or ``{"hours": 10_400}`` (and
            ``"date"``, where a limit by the calendar needs one before the
            period); or that and the number of the next time, ``("2027-04-01",
            1)``, which a rule's ``count`` goes by.

        Returns
        -------
        TaskDue

        Examples
        --------
        $250 every 30 days from 20 November 2026, at 7% a year, over the
        first year:

        >>> from repyability.schedule import Recurrence, Task
        >>> task = Task(
        ...     "grease bearings",
        ...     every=Recurrence.every(30, "days", "2026-11-20"),
        ...     cost=250.0,
        ... )
        >>> year = task.due("2026-11-20", "2027-11-19", discount=0.07)
        >>> year.count, year.cost, round(year.npv, 2)
        (13, 3250.0, 3144.1)
        """
        meters = sorted({k.meter for k in self._limits() if k.meter})
        changes = _Changes(
            f"Task {self.name!r}", meters, deferred, skipped, restarted
        )
        return self._due(
            start, end, {"usage": usage}, discount, escalation, changes
        )

    def _due(
        self,
        start,
        end,
        context: Dict[str, Any],
        discount=None,
        escalation=None,
        changes: Optional[_Changes] = None,
    ) -> TaskDue:
        """``due`` with what the limits need (a later release's usage
        forecast) in ``context``."""
        start, end = _period(start, end)
        discount = _discount.yearly(discount)
        given, discount = discount, _discount.net(discount, escalation)
        clock = _Clock(self, start, end, context, changes=changes)
        kinds = clock.kinds
        keys = [kind.key for kind in kinds]
        dates, which, done_on, late, on_time = [], [], [], [], []
        past = []
        moments, readings, stops = [], [], []
        overdue, unvisited = False, None
        # For each limit, the first time another set the date while it was
        # pending: (the date set, its own due point, or None past the
        # forecast), for the note on a limit that sets none.
        beaten: Dict[str, Tuple[_Due, Optional[_Due]]] = {}
        for _ in range(_MAX_DUES):
            due = clock.pending()
            if due is None:
                break
            if clock.own is None and due.moment.date() <= end:
                for key, n in zip(keys, clock.nexts):
                    if key != due.limit and key not in beaten:
                        beaten[key] = (due, n)
            day = due.moment.date()
            if day > end:
                break
            on: Optional[date] = day
            status, to = clock.move(due)
            if status == "skipped":
                clock.skip(due)
                continue
            if to is not None:
                overdue, on = overdue or day < start, to.moment.date()
            elif day < start:
                overdue, on = True, start
            elif self.visits is not None:
                # At the first visit on or after its date: on its date
                # when due, as with no visits.
                on = self.visits.on_or_after(day)
                if on is None:
                    unvisited = day  # no visit left to do it at
                    break
            else:
                on = day
            at = to or _Done(_done_at(on, due.moment))
            done = at.moment
            if done.date() > end:
                break  # done after the period: not this period's work
            days_late = (done.date() - day).days
            dates.append(day)
            moments.append(due.moment)
            readings.append(due.reading)
            stops.append(due.stop_after)
            which.append(due.limit)
            done_on.append(done.date())
            late.append(days_late)
            on_time.append(clock.limit_of(due).place(due, at) == 0)
            past.append(clock.past(at))
            clock.done(due, at, done)
        else:
            raise RuntimeError(
                f"Task {self.name!r} falls due more than {_MAX_DUES} times "
                "in the period."
            )
        count = len(dates)
        notes = _forecast_covers(kinds, start, end, context.get("usage"))
        notes += _visits_end(self.visits, unvisited)
        notes += clock.notes(end)
        notes += self._notes(start, end)
        other = "the other limit" if len(kinds) < 3 else "another limit"
        for key, kind in zip(keys, kinds):
            if key not in beaten or key in which:
                continue
            if self.which == "last":
                notes.append(
                    f'The limit "{kind.describe()}" set none of the dates: '
                    f"it was always reached before {other}."
                )
            else:
                notes.append(_unused_limit(kind, *beaten[key], other))
        if overdue:
            notes.insert(
                0,
                f"Overdue at {start}: due on {dates[0]}, "
                f"{_when_last_done(self)}; assumed done on {done_on[0]}.",
            )
        npv = eac = None
        if discount is not None:
            if self.cost is None:
                notes.append(
                    "No present value: the task has no cost (give cost=)."
                )
            else:
                npv = _present_value(self.cost, discount, start, done_on)
                eac = _discount.equivalent_annual(
                    npv, discount, _years(start, end)
                )
                notes.append(_discount.words(given, start, escalation))
        return TaskDue(
            task=self.name,
            start=start,
            end=end,
            dates=tuple(dates),
            limits=tuple(which),
            done=tuple(done_on),
            late=tuple(late),
            on_time=tuple(on_time),
            overdue=overdue,
            count=count,
            cost=None if self.cost is None else count * self.cost,
            hours=None if self.duration is None else count * self.duration,
            resets=next((k.resets for k in kinds if k.resets), False),
            notes=tuple(notes),
            moments=tuple(moments),
            readings=tuple(readings),
            stops_after=tuple(stops),
            discount=given,
            npv=npv,
            eac=eac,
            unvisited=unvisited,
            past_limit=tuple(past),
            changes=tuple(clock.changes),
        )

    def long_run_value(
        self, start, discount, *, precision: float = 1e-9, escalation=None
    ) -> LongRunValue:
        """What the task is worth on ``start`` repeating for ever: the
        present value of its cost every time it is done from ``start``
        on, at a yearly discount rate.

        A plain interval of days or weeks (no second limit, visits,
        season or excluded dates) is a geometric sum, in closed form:
        ``cost / (1 - (1 + discount) ** (-days / 365.25))`` from the
        first time it is done. Any other task is summed date by date
        until what is left cannot matter: a task is done once a day at
        most, so the dates after any day are worth less than a task done
        every day from then, and the sum stops where that is under
        ``precision`` of the total.

        Parameters
        ----------
        start : datetime.date or str
            The date the costs are discounted to; the task's dates from
            it count (an overdue task is done on it).
        discount : float
            The yearly discount rate, more than 0 (0.07 for 7% a year).
        escalation : float, optional
            The effective yearly rate the cost escalates at from its price
            today (0.03 for 3% a year), below ``discount``: the value is
            taken at the net yearly rate ``(1 + discount) / (1 +
            escalation) - 1``. By default None: today's price.
        precision : float, optional
            For a task that is summed: the most the dates left out may
            add, as a share of the value; by default 1e-9.

        Returns
        -------
        LongRunValue

        Raises
        ------
        ValueError
            The task has no cost; ``discount`` is 0 (the costs add up
            without end: ``due`` gives a period's); its dates end (given
            dates: ``due`` to the last gives the whole value); a limit is
            by use (``Usage``: it follows a usage forecast, which ends);
            or the rate is too low for the sum to settle to ``precision``
            by the year 9999.

        Examples
        --------
        $250 every 30 days from 20 November 2026, at 7% a year:

        >>> from repyability.schedule import Recurrence, Task
        >>> task = Task(
        ...     "grease bearings",
        ...     every=Recurrence.every(30, "days", "2026-11-20"),
        ...     cost=250.0,
        ... )
        >>> value = task.long_run_value("2026-11-20", 0.07)
        >>> round(value.npv), value.method
        (45112, 'closed form')
        """
        start = _date(start, "start")
        discount = _discount.yearly(discount, required=True)
        assert discount is not None
        given, discount = discount, _discount.net(discount, escalation)
        assert discount is not None
        if escalation is not None and not discount > 0.0:
            raise ValueError(
                f"The cost escalates at {_discount.percent(escalation)} a "
                f"year, no slower than the discount of "
                f"{_discount.percent(given)}: repeating for ever, it is "
                "worth without end. Ask for a period's value with "
                "due(start, end, discount=, escalation=)."
            )
        if not (_is_number(precision) and 0.0 < float(precision) < 1.0):
            raise ValueError(
                "precision must be a share of the value, more than 0 and "
                f"less than 1 (such as 1e-9); got {precision!r}."
            )
        if self.cost is None:
            raise ValueError(
                f"Task {self.name!r} has no cost to value: give cost=."
            )
        self._check_for_ever(start, discount)
        notes = [_discount.words(given, start, escalation)]
        gap = self._plain_gap()
        to: Optional[date] = None
        count: Optional[int] = None
        if self.cost == 0.0:
            npv, method, left = 0.0, "closed form", 0.0
            notes.append("The task costs nothing each time.")
        elif gap is not None:
            # The interval repeats exactly from the second time the task
            # is done (the first may be an overdue one, done on start).
            assert isinstance(self.every, Recurrence)
            assert self.every.anchor is not None
            known = max(start, self.every.anchor, self.last_done or start)
            first, second = self._due(
                start, known + timedelta(days=2 * gap), {}
            ).done[:2]
            npv = _present_value(self.cost, discount, start, [first])
            npv += self.cost * _discount.perpetuity(
                discount,
                _discount.years_from(start, second),
                gap / _discount.DAYS_A_YEAR,
            )
            method, left = "closed form", 0.0
            notes.append(
                f"Done on {first}, then every {gap} days from {second}, "
                "for ever: a geometric sum."
            )
        else:
            npv, left, to, count = self._summed(
                start, discount, float(precision)
            )
            method = "summed"
            notes.append(
                f"Summed date by date to {to} ({count} times); a task done "
                f"every day after it would add {left:.3g}, which this one "
                "cannot exceed."
                if count
                else f"Its rules leave it no date to {to}, as far as dates "
                "go: it is never done, and costs nothing."
            )
        return LongRunValue(
            task=self.name,
            start=start,
            discount=given,
            npv=npv,
            eac=_discount.equivalent_annual(npv, discount, math.inf),
            method=method,
            precision=left,
            summed_to=to,
            count=count,
            notes=tuple(notes),
        )

    def _check_for_ever(self, start: date, discount: Optional[float]) -> None:
        """Refuse what has no long-run value, saying what to run: dates
        that end, a limit by use, no discount (None where what is asked for
        is a year's cost in the long run, which needs none). (Its price is
        the caller's: the task's cost for ``long_run_value``, the task's or
        the part's for ``task_value``.)"""
        if discount == 0.0:
            raise ValueError(
                "With no discount (discount=0) a task repeating for ever "
                "costs without end: give a yearly rate above 0, or ask for "
                "a period's cost with due(start, end)."
            )
        kinds = self._limits()
        if not all(isinstance(kind, _CalendarLimit) for kind in kinds):
            raise ValueError(
                f"Task {self.name!r} has a limit by use, which follows a "
                "usage forecast, and a forecast ends: ask for the present "
                "value over the forecast with due(start, end, usage=..., "
                "discount=...)."
            )
        rules = [kind.rule for kind in kinds]
        what = "is on"
        if self.visits is not None and self.visits._last_date is not None:
            what, rules = "is done at visits on", [self.visits]
        ends = [r._last_date for r in rules if r._last_date is not None]
        if len(ends) < len(rules):
            return
        last = max(ends)
        given = "given dates" if all(r.given for r in rules) else "dates"
        raise ValueError(
            f"Task {self.name!r} {what} {given}, which end on {last}: "
            + (
                "nothing is left of it from then."
                if last < start
                else f"due({start}, {last}, discount=...) gives its whole "
                "present value."
            )
        )

    def _plain_gap(self) -> Optional[int]:
        """The days between a plain interval's dates (every so many days
        or weeks, and nothing else that moves a date); None for any other
        task."""
        rule = self.every
        if (
            self.also is not None
            or self.visits is not None
            or self.first_due is not None
            or not isinstance(rule, Recurrence)
            or rule.rule != "every"
            or rule.unit not in ("days", "weeks")
            or rule.season is not None
            or rule.excluding
            or rule.days_off
        ):
            return None
        return rule.every_n * (7 if rule.unit == "weeks" else 1)

    def _summed(self, start: date, discount: float, precision: float):
        """The task's present value summed date by date, to where a task
        done every day after could add no more than ``precision`` of it:
        the value, that bound, the last date summed to and the count."""
        assert self.cost is not None
        day = 1.0 / _discount.DAYS_A_YEAR
        rate = _discount.continuous(discount)
        latest = (date.max - start).days
        days = min(int(_FIRST_YEARS * _discount.DAYS_A_YEAR), latest)
        # The whole value is no more than a task every day from start, so
        # the bound cannot be under the precision before this many days.
        soonest = -math.log(precision) / rate * _discount.DAYS_A_YEAR - 1.0
        while soonest <= latest:
            end = start + timedelta(days=days)
            done = self._due(start, end, {}).done
            npv = _present_value(self.cost, discount, start, done)
            # Every day after ``end``, for ever.
            left = self.cost * _discount.perpetuity(
                discount, (days + 1) * day, day
            )
            if npv > 0.0 and left <= precision * npv:
                return npv, left, end, len(done)
            if days == latest:
                if not done:  # (Never done: the calendar has come round.)
                    return 0.0, 0.0, end, 0
                break
            # Where the bound falls to the precision of what is summed so
            # far (the whole value is no less); twice as far with nothing
            # summed yet.
            if npv > 0.0:
                more = math.log(left / (precision * npv)) / rate
                days = days + int(more * _discount.DAYS_A_YEAR) + 1
            else:
                days = 2 * days
            days = min(days, latest)
        raise ValueError(
            f"At {_discount.percent(discount)} a year the sum does not "
            f"settle to precision={precision:g} by the year 9999, as far "
            "as dates go: give a looser precision=, or ask for a period's "
            "present value with due(start, end, discount=...)."
        )

    def _notes(self, start: date, end: date) -> List[str]:
        out: List[str] = []
        for rule in (*_rules(self._limits()), self.visits):
            if rule is not None:
                out.extend(rule.notes(start, end).text)
        return out

    # -- saving --------------------------------------------------------

    def to_dict(self) -> dict:
        """The task as plain data, for JSON: a ``"kind"`` and a
        ``"version"``, its limits and visits as their own ``to_dict()``,
        dates as ISO text, and the options given.

        Returns
        -------
        dict
        """
        out: Dict[str, Any] = {"kind": "task", "name": self.name}
        out.update(_limits_to_dict(self))
        if self.last_done is not None:
            out["last_done"] = self.last_done.isoformat()
        if self.tolerance:
            out["tolerance"] = _windows.to_plain(self.tolerance)
        if self.visits is not None:
            out["visits"] = self.visits.to_dict()
        for key in ("cost", "duration", "resets", "last_done_reading"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if not _is_whole(self.tolerance):
            out["version"] = LATEST
        return out

    @classmethod
    def from_dict(cls, data) -> "Task":
        """A task from its ``to_dict()``.

        Parameters
        ----------
        data : dict
            The saved task.

        Returns
        -------
        Task
        """
        if not isinstance(data, dict) or data.get("kind") != "task":
            raise ValueError(
                f"This is not a saved task (no kind 'task'); got {data!r}."
            )
        version = data.get("version", VERSION)
        if not _is_whole(version) or version > LATEST:
            raise ValueError(
                f"This task was saved by a later version (format "
                f"{version!r}); upgrade RePyability to read it."
            )
        return cls(
            data["name"],
            every=_limit_from_dict(data["every"]),
            also=_also_from_dict(data.get("also")),
            last_done=data.get("last_done"),
            tolerance=_windows.from_plain(data.get("tolerance", 0)),
            visits=(
                None
                if "visits" not in data
                else Recurrence.from_dict(data["visits"])
            ),
            cost=data.get("cost"),
            duration=data.get("duration"),
            resets=data.get("resets"),
            last_done_reading=data.get("last_done_reading"),
            **_later_from_dict(data),
        )


def _later_from_dict(data) -> Dict[str, Any]:
    """What a task's clock may have that the first saved form did not."""
    return {
        "which": data.get("which", "first"),
        "first_due": data.get("first_due"),
        "limit": [_windows.from_plain(x) for x in data.get("limit", ())],
        "last_due": data.get("last_due"),
        "last_due_reading": data.get("last_due_reading"),
    }


def _limits_to_dict(task: Task) -> Dict[str, Any]:
    """A task's limits as saved: the ``"version"`` they need, ``"every"``,
    and ``"also"``, one limit or a list of them; and which of them it goes by
    and when it is first due, where they are given."""
    every, *more = saved = [limit.to_dict() for limit in task._limits()]
    out: Dict[str, Any] = {"version": VERSION, "every": every}
    if more:
        out["also"] = more if len(more) > 1 else more[0]
    known = len(out)
    if task.which != "first":
        out["which"] = task.which
    if task.limit:
        out["limit"] = _windows.to_plain(task.limit)
    for key in ("first_due", "last_due", "last_due_reading"):
        if getattr(task, key) is not None:
            out[key] = _plain(getattr(task, key))
    later = {"first", "readings", "until", "count"}
    if (
        len(out) > known
        or isinstance(task.resets, str)
        or any(later & set(x) for x in saved)
    ):
        out["version"] = LATEST
    return out


def _also_from_dict(data) -> Any:
    if isinstance(data, (list, tuple)):
        return [_limit_from_dict(limit) for limit in data]
    return None if data is None else _limit_from_dict(data)


def _limit_from_dict(data) -> Any:
    kind = data.get("kind") if isinstance(data, dict) else None
    if kind == "recurrence":
        return Recurrence.from_dict(data)
    if kind in LIMIT_KINDS:
        return LIMIT_KINDS[kind].from_dict(data)
    raise ValueError(f"A saved limit has an unknown kind {kind!r}.")


# ------------------------------------------------------------ periods


def _periods(start: date, end: date, period: str, year_start: int = 1):
    """The periods from ``start`` to ``end``, each ``(first, last)``, cut
    to the dates asked for."""
    out: List[Tuple[date, date]] = []
    first = period_start(start, period, year_start)
    while first <= end:
        following = step_period(first, period, 1)
        out.append(
            (max(first, start), min(following - timedelta(days=1), end))
        )
        first = following
    return out


def _each_forecast(
    tasks: Sequence[Task], usage, what: str = "task"
) -> Dict[str, Any]:
    """Each task's usage forecast (or package's, ``what``), by its name: the
    one given for them all, or its own."""
    names = [task.name for task in tasks]
    if not isinstance(usage, Mapping):
        return dict.fromkeys(names, usage)
    for name in usage:
        if name not in names:
            raise ValueError(
                f"usage has a forecast for {name!r}, which is none of the "
                f"{what}s ({', '.join(map(repr, names))})."
            )
    for task in tasks:
        if task.name not in usage and any(k.meter for k in task._limits()):
            raise ValueError(
                f"{what.capitalize()} {task.name!r} falls due by use, and "
                "usage has no "
                f"forecast for it: add one by its name, {{{task.name!r}: "
                "DutyPlan(...).forecast(...)}."
            )
    return {name: usage.get(name) for name in names}


def work_by_period(
    tasks: Sequence[Task],
    period,
    start,
    end,
    usage=None,
    *,
    discount=None,
    escalation=None,
    year_start=1,
) -> WorkByPeriod:
    """The work tasks need in each calendar period from ``start`` to
    ``end`` (both included): how many are done, their hours and cost,
    each counted in the period it is done in.

    Parameters
    ----------
    tasks : sequence of Task
        The tasks, with names that differ.
    period : {"day", "week", "month", "quarter", "year"}
        The periods (a week runs Monday to Sunday; years and quarters
        start in the month ``year_start``); the first and last are cut
        to ``start`` and ``end``.
    start, end : datetime.date or str
        The first and last dates.
    usage : UsageForecast or dict, optional
        The map from dates to meter readings, for tasks with a limit by
        use (see ``Task.due``); for tasks on assets that run different
        hours, each one's by the task's name: ``{"Pump A service":
        usage_a, "Pump B service": usage_b}``.
    discount : float, optional
        A yearly discount rate (0.07 for 7% a year): the result then has
        each period's ``npv`` (its costs' present value on ``start``, each
        task discounted from the date it is done), ``total_npv`` and
        ``eac``. By default None: no present values.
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
    WorkByPeriod

    Examples
    --------
    >>> from repyability.schedule import Recurrence, Task, work_by_period
    >>> inspect = Task("inspect", every=Recurrence.weekly("Mon"),
    ...                duration=1.5, cost=120.0)
    >>> work = work_by_period([inspect], "month", "2026-11-16", "2027-01-31")
    >>> work.count, work.hours
    ((3, 4, 4), (4.5, 6.0, 6.0))
    """
    if period not in PERIODS:
        raise ValueError(
            f"period must be one of {', '.join(map(repr, PERIODS))}; got "
            f"{period!r}."
        )
    if isinstance(tasks, Task) or not all(isinstance(t, Task) for t in tasks):
        raise TypeError("tasks must be a list of Task.")
    names = [t.name for t in tasks]
    if len(set(names)) != len(names):
        raise ValueError(
            "Each task needs its own name, to be told apart in the result."
        )
    start, end = _period(start, end)
    year_start = year_start_month(year_start)
    discount = _discount.yearly(discount)
    given, discount = discount, _discount.net(discount, escalation)
    spans = _periods(start, end, period, year_start)
    firsts = [a for a, _ in spans]
    n = len(spans)
    count, hours, cost = [0] * n, [0.0] * n, [0.0] * n
    worth: List[List[float]] = [[] for _ in range(n)]
    listed: List[List[Tuple[str, date]]] = [[] for _ in range(n)]
    by_task: Dict[str, Tuple[int, ...]] = {}
    forecasts = _each_forecast(tasks, usage)
    # The tasks each note on what is not counted is of.
    left_out: Dict[str, List[str]] = {}
    for task in tasks:
        due = task.due(start, end, usage=forecasts[task.name])
        for note in (
            *_forecast_covers(
                task._limits(), start, end, forecasts[task.name]
            ),
            *_visits_end(task.visits, due.unvisited),
        ):
            left_out.setdefault(note, []).append(task.name)
        mine = [0] * n
        for day in due.done:
            index = max(i for i, first in enumerate(firsts) if first <= day)
            mine[index] += 1
            count[index] += 1
            listed[index].append((task.name, day))
            if task.duration is not None:
                hours[index] += task.duration
            if task.cost is not None:
                cost[index] += task.cost
                if discount is not None:
                    worth[index].append(
                        task.cost * _discount.factor_on(discount, start, day)
                    )
        by_task[task.name] = tuple(mine)
    npv = total_npv = eac = None
    notes = [f"{', '.join(of)}: {note}" for note, of in left_out.items()]
    if discount is not None:
        npv = tuple(math.fsum(x) for x in worth)
        total_npv = math.fsum(npv)
        eac = _discount.equivalent_annual(
            total_npv, discount, _years(start, end)
        )
        notes.append(_discount.words(given, start, escalation))
        missing = [t.name for t in tasks if t.cost is None]
        if missing:
            notes.append(
                "The present values leave out the tasks with no cost: "
                f"{', '.join(missing)}."
            )
    return WorkByPeriod(
        period=period,
        starts=tuple(firsts),
        ends=tuple(b for _, b in spans),
        count=tuple(count),
        hours=tuple(hours),
        cost=tuple(cost),
        by_task=by_task,
        tasks=tuple(
            tuple(sorted(x, key=lambda p: (p[1], p[0]))) for x in listed
        ),
        no_hours=tuple(t.name for t in tasks if t.duration is None),
        no_cost=tuple(t.name for t in tasks if t.cost is None),
        discount=given,
        npv=npv,
        total_npv=total_npv,
        eac=eac,
        notes=tuple(notes),
    )
