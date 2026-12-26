"""The map between moments and meter readings that a duty plan gives.

``DutyPlan.forecast`` returns a ``UsageForecast``: for each meter, a
running total against time, a straight line between the moments the
plan changes, flat while the equipment is off, and stepping up by a run's
starts. It answers both ways: the readings at a moment (``at``), the
moment a meter reaches a reading (``when``), the amount in each calendar
period (``by_period``), operating time since the start and back
(``model_time``, ``moment``), the share of the time running (``duty``),
one meter per unit of another (``rate``) and the duty as steps
(``schedule``). ``Usage`` is a limit by use ("every 2,000 operating
hours") and ``UsageForecast.due`` puts it on dates.

A plan with a range of rates (2 to 4 h a day) gives three maps: the middle
one, which every method answers from, and the low and high ones beside
it (``low``, ``high``, ``earliest``, ``latest``). Where the plan is exact
(runs, shifts, rosters, all the time) the three agree.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from itertools import islice, zip_longest
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np

from repyability.rbd.results import _ResultMapping
from repyability.utils.checks import is_number
from repyability.utils.vectors import ROUNDED, running

from ._duty import Continuous, DutyPlan, Rate, pieces
from ._meters import (
    CALENDAR_PERIODS,
    UNITS,
    USE_UNITS,
    Clock,
    format_moment,
    nonnegative,
    positive,
    time_unit,
    to_plain,
    use_unit,
    year_start_month,
)
from ._recurrence import _date, _day_text, _listed, _midnight, _times, _whole
from ._windows import _Done, _Due, _keeps, _unknown, _Window

_HOUR_S = 3600.0
_ROWS = ("middle", "low", "high")


class _Plain(_ResultMapping):
    """A result whose ``to_dict`` writes moments as ISO text."""

    def to_dict(self) -> dict:
        return {name: to_plain(getattr(self, name)) for name in self}


@dataclass(frozen=True)
class Stretch(_Plain):
    """A stretch of a forecast with one source for its operating hours.

    Attributes
    ----------
    start, end : datetime
        When the stretch starts and ends.
    layer : str or None
        ``"specific"`` or ``"background"``; None where no part covers
        (nothing runs).
    description : str
        The part in words ("exact runs", "about 3 h a day").
    exact : bool
        Whether the hours are exact (runs, shifts, a roster, all the
        time, or nothing) rather than a general rate.
    """

    start: datetime
    end: datetime
    layer: Optional[str]
    description: str
    exact: bool


class Readings(Mapping):
    """The meters' readings at a moment: read as a mapping of meter to
    reading (``readings["hours"]``), with the moment, the low and high
    readings of a range of rates, and the stretch it falls in.

    Attributes
    ----------
    moment : datetime
    low, high : dict
        Each meter's reading under the low and the high rates (equal to
        the reading where the plan is exact).
    layer : str or None
        The layer of the stretch the moment falls in.
    """

    def __init__(self, moment, values, low, high, layer) -> None:
        self.moment = moment
        self._values = dict(values)
        self.low = dict(low)
        self.high = dict(high)
        self.layer = layer

    def __getitem__(self, meter):
        return self._values[meter]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __repr__(self) -> str:
        return f"Readings({self.moment}, {self._values})"

    def to_dict(self) -> dict:
        return to_plain(
            {
                "moment": self.moment,
                "readings": self._values,
                "low": self.low,
                "high": self.high,
                "layer": self.layer,
            }
        )


@dataclass(frozen=True)
class Crossing(_Plain):
    """When a meter reaches a reading: returned by ``UsageForecast.when``.

    Attributes
    ----------
    meter : str
    reading : float
    moment : datetime or None
        When the meter reaches the reading, by the middle map; None when
        it is not reached in the forecast (or was reached before it).
        Where whole runs are lost (``DutyPlan(lost="runs")``), its median.
    earliest, latest : datetime or None
        The same under the high and the low rates of a range (equal to
        ``moment`` where the plan is exact; None past the forecast); where
        whole runs are lost, its 5th and 95th percentiles.
    last_stop_before : datetime or None
        The last time the equipment stopped before it reaches the reading
        (the last chance to do a task early while it is off).
    next_stop_after : datetime or None
        The first time it stops at or after then (when a task due mid-run
        can be done). None where the stretch is a general rate, which has
        no stops, or where the stop is not known.
    layer : str or None
        The layer of the stretch it falls in.
    exact : bool
        Whether the moment is exact (in a stretch of runs, shifts, a roster
        or all the time, and the same under low and high rates; where
        whole runs are lost, its percentiles in such a stretch are exact,
        while one in a stretch of a general rate rests on that rate).
    already_reached : bool
        Whether the meter had already reached the reading at the
        forecast's start (where whole runs are lost, with a chance of at
        least a half: its median moment at or before the start).
    """

    meter: str
    reading: float
    moment: Optional[datetime]
    earliest: Optional[datetime]
    latest: Optional[datetime]
    last_stop_before: Optional[datetime]
    next_stop_after: Optional[datetime]
    layer: Optional[str]
    exact: bool
    already_reached: bool


@dataclass(frozen=True)
class UsageDue(_Plain):
    """When a limit by use falls due: returned by ``UsageForecast.due``.

    Attributes
    ----------
    meter : str
    every : float or None
        The limit, in the meter's unit; None for given readings
        (``Usage.at``).
    last_done_reading : float or None
        The meter's reading when the task was last done (None: never).
    readings : tuple of float
        The readings at which it falls due from the window's start to its
        end.
    moments, earliest, latest, last_stops_before, next_stops_after, layers
        Each due reading's ``Crossing`` fields, in order.
    exact : tuple of bool
    overdue : bool
        Whether the first due reading had already been reached at the
        window's start (it is then the first of ``readings``, with the
        moment None).
    count : int
        How many fall due in the window.
    """

    meter: str
    every: Optional[float]
    last_done_reading: Optional[float]
    readings: Tuple[float, ...]
    moments: Tuple[Optional[datetime], ...]
    earliest: Tuple[Optional[datetime], ...]
    latest: Tuple[Optional[datetime], ...]
    last_stops_before: Tuple[Optional[datetime], ...]
    next_stops_after: Tuple[Optional[datetime], ...]
    layers: Tuple[Optional[str], ...]
    exact: Tuple[bool, ...]
    overdue: bool
    count: int


@dataclass(frozen=True)
class PeriodUsage(_Plain):
    """Each meter's amount in each calendar period: returned by
    ``UsageForecast.by_period``. A period runs from its start up to (not
    including) its end; the first starts at the forecast's start and the
    last ends at its end.

    Attributes
    ----------
    period : str
    starts, ends : tuple of datetime
    usage : dict
        Each meter's amount in each period (by the middle map).
    low, high : dict
        The same under the low and the high rates.
    at_end : dict
        Each meter's reading at each period's end.
    """

    period: str
    starts: Tuple[datetime, ...]
    ends: Tuple[datetime, ...]
    usage: Dict[str, Tuple[float, ...]]
    low: Dict[str, Tuple[float, ...]]
    high: Dict[str, Tuple[float, ...]]
    at_end: Dict[str, Tuple[float, ...]]


@dataclass(frozen=True)
class DutySchedule(_Plain):
    """The duty as steps over calendar time since the forecast's start:
    from ``times[k]`` (in ``unit``) the equipment runs ``shares[k]`` of
    the time (1 while running, 0 while off, the rate's share on a general
    rate). Returned by ``UsageForecast.schedule``. For a life in a unit
    of use (``use``, such as ``"km"``), each ``shares[k]`` is instead the
    rate of that use per ``unit`` of time (400 km a day is ``16.67`` km
    an hour), any number from 0.

    Attributes
    ----------
    unit : str
    times : tuple of float
    shares : tuple of float
    use : str or None
        The unit of use the shares are rates of; None for shares of the
        time (a life in operating time).
    """

    unit: str
    times: Tuple[float, ...]
    shares: Tuple[float, ...]
    use: Optional[str] = None


@dataclass(frozen=True, init=False)
class Usage:
    """A limit by use: every so much of a meter, such as ``Usage(2000,
    "hours")`` (every 2,000 operating hours) or ``Usage(500, "starts")``;
    or given readings of it, each once
    ([`Usage.at`][repyability.schedule.Usage.at]).

    Parameters
    ----------
    amount : float
        The interval, in the meter's unit.
    meter : str, default "hours"
        The meter it goes by.
    first : float, optional
        The reading at which it falls due the first time, where that is
        not an interval on from 0: a run-in service at 50 hours and then
        every 250, or an inspection at 3,000 hours and then every 500. It
        is for a task never done, one last done neither on a date nor at
        a reading above 0; once done, only the interval counts.
    until : datetime.date or str, optional
        The last date it may fall due on, included.
    count : int, optional
        How many times it falls due in all, the first at ``first`` (or an
        interval on from 0): 4 for every 1,000 hours to 4,000. Give
        ``until`` or ``count``, not both.

    Examples
    --------
    >>> from repyability.schedule import Usage
    >>> Usage(2000, "hours").describe()
    'every 2,000 hours'
    >>> Usage(250, "hours", first=50).describe()
    'first at 50 hours, then every 250'
    >>> Usage(1000, "hours", first=5000, count=4).describe()
    'first at 5,000 hours, then every 1,000, 4 times'
    """

    amount: Any  # (None for given readings)
    meter: str
    first: Optional[float]
    readings: Tuple[float, ...]
    by: Tuple[date, ...]
    until: Optional[date]
    count: Optional[int]

    def __init__(
        self,
        amount,
        meter: str = "hours",
        *,
        first=None,
        until=None,
        count=None,
    ) -> None:
        if first is not None:
            first = positive(first, "first (the reading it is first due at)")
        if until is not None and count is not None:
            raise ValueError(
                "A limit by use ends on a date (until=) or after so many "
                "times (count=): give one of them."
            )
        self._set(
            meter,
            amount=positive(amount, "Usage amount"),
            first=first,
            until=None if until is None else _date(until, "until"),
            count=None if count is None else _whole(count, "count"),
        )

    def _set(self, meter, **given) -> None:
        if not isinstance(meter, str) or not meter:
            raise ValueError(f"meter must name a meter; got {meter!r}.")
        values: Dict[str, Any] = dict.fromkeys(
            ("amount", "first", "until", "count")
        )
        values.update({"meter": meter, "readings": (), "by": (), **given})
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @classmethod
    def at(cls, readings, meter: str = "hours", *, by=None) -> "Usage":
        """A limit at given readings of a meter, each once, as
        [`Recurrence.on`][repyability.schedule.Recurrence.on] is for given
        dates: a job of its own at 50 hours, or inspections at 500 and
        2,000.

        Parameters
        ----------
        readings : float or sequence of float
            The reading it falls due at, or each of them in order.
        meter : str, default "hours"
            The meter they are of.
        by : datetime.date or str, or a sequence of them, optional
            The date each reading's job falls due on if the meter has not
            got there: 50 hours or a month, whichever comes first.

        Returns
        -------
        Usage

        Examples
        --------
        >>> from repyability.schedule import Usage
        >>> Usage.at(50, by="2027-02-04").describe()
        'at 50 hours or on 4 Feb 2027'
        >>> Usage.at([500, 2000], "starts").describe()
        'at 500 and 2,000 starts'
        """
        given = [readings] if is_number(readings) else readings
        if not isinstance(given, (list, tuple, np.ndarray)) or not len(given):
            raise ValueError(
                "readings must be a meter reading, or a list of them in "
                f"order, such as [500, 2000]; got {readings!r}."
            )
        at = tuple(positive(x, "Each of the readings") for x in given)
        days = [by] if isinstance(by, (str, date)) else list(by or ())
        dates = tuple(_date(day, "by") for day in days)
        if by is not None and len(dates) != len(at):
            raise ValueError(
                f"by gives {len(dates)} dates for {len(at)} readings: give "
                "each reading's, the date its job falls due on if the meter "
                "has not got there."
            )
        values: Any
        for name, values in (("readings", at), ("by", dates)):
            if list(values) != sorted(set(values)):
                raise ValueError(
                    f"{name} must be in order, each after the one before; "
                    f"got {', '.join(map(str, values))}."
                )
        self = object.__new__(cls)
        self._set(meter, readings=at, by=dates)
        return self

    def describe(self) -> str:
        at = [f"{x:,.6g}" for x in self.readings]
        if self.by:
            days = [f"or on {_day_text(day)}" for day in self.by]
            return ", and ".join(
                f"at {x} {self.meter} {day}" for x, day in zip(at, days)
            )
        if at:
            return f"at {_listed(at)} {self.meter}"
        text = f"every {self.amount:,.6g} {self.meter}"
        if self.first is not None:
            text = (
                f"first at {self.first:,.6g} {self.meter}, then every "
                f"{self.amount:,.6g}"
            )
        if self.until is not None:
            text += f", until {_day_text(self.until)}"
        if self.count is not None:
            text += f", {_times(self.count)}"
        return text

    def _times_by(self, reading: float) -> int:
        """How many of its own readings the meter has got to at
        ``reading``."""
        first = self.amount if self.first is None else self.first
        on = (reading - first) / self.amount
        return max(math.floor(on + 1e-9) + 1, 0)

    def _from(self, last: Optional[float], done: bool) -> Tuple[float, int]:
        """The reading its dues are counted from, and how many intervals on
        from it the first is, for a task last done at ``last`` (None or 0:
        never, unless ``done``)."""
        if self.first is not None and not last and not done:
            return self.first, 0
        assert last is not None
        return float(last), 1

    def _task_limit(self, key: str, resets) -> "_UsageLimit":
        """This limit as a ``Task``'s ``every=`` or ``also=``: it counts
        again from the reading when the task is done unless ``resets`` is
        False (then it keeps to multiples from the last done reading).
        Given readings are what they are."""
        if self.readings:
            resets = False
        return _UsageLimit(self, key, True if resets is None else resets)

    def _targets(self, last: Optional[float]) -> Iterator[float]:
        """The readings it falls due at after one last done at ``last``
        (None or 0: never), one after another."""
        every = self._every_target(last)
        if self.count is None:
            return every
        return islice(every, max(self.count - self._times_by(last or 0.0), 0))

    def _every_target(self, last: Optional[float]) -> Iterator[float]:
        if self.readings:
            yield from (x for x in self.readings if x > (last or 0.0))
            return
        base, index = self._from(last, False)
        # (Each from the first: a running sum drifts with the times in it.)
        while True:
            yield base + index * self.amount
            index += 1

    def to_dict(self) -> dict:
        if self.readings:
            given = {"kind": "usage", "readings": list(self.readings)}
            if self.by:
                given["by"] = [day.isoformat() for day in self.by]
            return {**given, "meter": self.meter}
        out = {"kind": "usage", "amount": self.amount, "meter": self.meter}
        if self.first is not None:
            out["first"] = self.first
        if self.until is not None:
            out["until"] = self.until.isoformat()
        if self.count is not None:
            out["count"] = self.count
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Usage":
        if data.get("kind") != "usage":
            raise ValueError(f"Not a usage limit: kind {data.get('kind')!r}.")
        if "readings" in data:
            return cls.at(data["readings"], data["meter"], by=data.get("by"))
        options = {key: data.get(key) for key in ("first", "until", "count")}
        return cls(data["amount"], data["meter"], **options)


@dataclass(frozen=True)
class _UsageLimit:
    """A ``Usage`` as a task's limit (the hook in ``_task.py``)."""

    usage: Usage
    key: str
    resets: Any

    @property
    def meter(self) -> str:
        return self.usage.meter

    def bind(self, task, start, end, context) -> "_BoundMeter":
        forecast = context.get("usage")
        if not isinstance(forecast, UsageForecast):
            raise ValueError(
                f"Task {task.name!r} falls due by use "
                f"({self.usage.describe()}): give usage=, the forecast of "
                "its meters (DutyPlan(...).forecast(...), or "
                "UsageForecast.calendar(...) for calendar time)."
            )
        if self.meter not in forecast.meters:
            raise ValueError(
                f"Task {task.name!r} goes by meter {self.meter!r}, "
                f"which the usage forecast does not have (it has "
                f"{', '.join(map(repr, forecast.meters))})."
            )
        given, done = task.last_done_reading, task.last_done is not None
        reading = given.get(self.meter) if isinstance(given, dict) else given
        if reading is None and done:
            reading = forecast.at(task.last_done)[self.meter]
        new = (
            self.usage.readings
            or self.usage.first is not None
            or task._starts()
        )
        if reading is None and (given is not None or not new):
            raise ValueError(
                f"Task {task.name!r} falls due by use: give "
                + (
                    "last_done_reading= (the meter reading when it was last "
                    "done; 0 where it never was)."
                    if given is None
                    else f"the reading of {self.meter!r} when it was last "
                    f"done too (last_done_reading={given} has none), or "
                    "last_done= to read it from the usage forecast."
                )
            )
        if self.usage.readings:
            return _BoundReadings(self, forecast, reading, start, task.name)
        if task._starts():  # (its first due point is to come: ``begin``)
            reading = reading or 0.0
        last, index = self.usage._from(reading, done)
        return _BoundUsage(self, forecast, last, index, start, task.name)

    def describe(self) -> str:
        return self.usage.describe()

    def to_dict(self) -> dict:
        return self.usage.to_dict()


def _within(forecast, moment) -> bool:
    """Whether ``moment`` is in ``forecast`` (an overdue task's due moment
    is before it)."""
    try:
        return forecast._seconds(moment) >= forecast._start_s
    except ValueError:
        return False


def _by(forecast, moment, done) -> bool:
    """Whether ``moment`` is at or before ``done`` (one before the
    forecast, an overdue one, is)."""
    try:
        return forecast._seconds(moment) <= forecast._seconds(done)
    except ValueError:
        return True


#: The smallest interval, as a share of the reading, a task by use takes:
#: about 4,000 last bits of it, so that the dues are told apart, each the
#: interval on to within some 2**-12 of it.
_FINEST = 2.0**-40


class _BoundMeter:
    """A limit by use in one ``Task.due`` call."""

    def __init__(self, limit, forecast, start, name) -> None:
        self.limit, self.forecast = limit, forecast
        self.meter, self.start, self.name = limit.meter, start, name
        # The due that is pending: whether the meter then reads its reading
        # (it had passed one overdue, and a run's start may step past one).
        self.pending: Any = None
        self.reads = False
        self.window = _Window()

    @property
    def moment(self) -> Optional[datetime]:
        """When it is next due."""
        return None if self.pending is None else self.pending.moment

    def begin(self, due) -> None:
        """The task is first due at ``due``."""

    def _reading(self, done) -> float:
        """What the meter read when something was done."""
        if done.meter == self.meter and done.forecast is self.forecast:
            return done.reading
        when = self._known(done.moment)
        if self._lost():
            return self._met(when)
        return self.forecast.at(when)[self.meter]

    def _restarted_at(self, at, given) -> float:
        """What the meter read at a restart ``at`` (``given`` as a date,
        readings or both)."""
        readings = dict(given.readings)
        if self.meter in readings:
            return readings[self.meter]
        if at.moment.date() < self.forecast.start.date():
            raise ValueError(
                f"{self.name!r} was restarted before the usage forecast "
                f"starts, and what {self.meter!r} read then is not known: "
                "give the reading, restarted=({"
                f"{self.meter!r}: ...}}, 1)."
            )
        return self._reading(at)

    def _due_reading(self, due) -> float:
        """What the meter reads at ``due``: its reading, or for one on a
        date, what it reads then."""
        if due.meter == self.meter:
            return due.reading
        return self._reading(_Done(due.moment))

    def place(self, due, done) -> int:
        """Where work done at ``done`` lies in the window of ``due``."""
        base = used = 0.0
        if self.window.by_use:
            if done.moment > self.forecast.end.replace(tzinfo=None):
                return 1  # past what is known of its use
            base = self._due_reading(due)
            used = self._reading(done) - base
        day = due.moment.date()
        days = (done.moment.date() - day).days
        return self.window.place(day, days, used, ROUNDED * abs(base))

    def span(self, due) -> Tuple[date, date]:
        """The first and last dates in the window of ``due``: from the day
        its meter gets to the least of it to the last day it reads the
        most."""
        day, f = due.moment.date(), self.forecast
        early, late = self.window.sides(day)
        base = 0.0
        if self.window.by_use:
            base = self._due_reading(due)
        if isinstance(early, float):
            at = f._crossing(self.meter, base - early, f._start_s).moment
            first = (at or f.start).date()
        else:
            first = day - timedelta(days=early)
        if isinstance(late, float):
            last = f._last_at(self.meter, base + late).date()
        else:
            last = day + timedelta(days=late)
        return min(first, day), max(last, day)

    def _lost(self) -> bool:
        """Whether whole runs are lost, so that the reading on a date is
        uncertain."""
        f = self.forecast
        return f._lost is not None and f._by_runs(self.meter)

    def _known(self, done: datetime) -> datetime:
        """When the meter is known from, for a task done at ``done``: then,
        or as the forecast starts (on the day it starts partway through,
        for one)."""
        return max(done, self.forecast.start.replace(tzinfo=None))

    def _due(self, target: float):
        f = self.forecast
        c = f._crossing(self.meter, target, 0.0)
        self.reads = c.moment is not None and not f._steps(self.meter, target)
        self.pending = None
        if c.moment is None and not c.already_reached:
            return None
        if c.moment is None:
            # Reached before the forecast: overdue, at its first moment.
            moment = min(
                f._moment(0.0).replace(tzinfo=None),
                datetime.combine(self.start, datetime.min.time())
                - timedelta(seconds=1),
            )
        else:
            moment = c.moment.replace(tzinfo=None)
        stop = c.next_stop_after
        self.pending = _Due(
            moment,
            self.limit.key,
            reading=target,
            meter=self.meter,
            stop_after=None if stop is None else stop.replace(tzinfo=None),
        )
        until = self.limit.usage.until
        over = until is not None and c.moment is not None
        return None if over and moment.date() > until else self.pending

    def _met(self, done) -> float:
        """Where whole runs are lost: the reading a task done at ``done``
        met, the largest of the totals the runs may have made by then that
        is reached by then by ``_crossing``'s rule (its median moment, the
        same ``percentiles``, at or before it), asked in hours run from
        the reading (no trip through the reading's rounding), and found
        by halving the totals, the rule being monotone."""
        f = self.forecast
        lost = f._lost
        assert lost is not None
        knots, values = f._map(self.meter)
        base = float(_value(knots, values[0], lost.origin))
        when = f._seconds(done)

        def reached(total: float) -> bool:
            # (To the microsecond a moment is known to: a total reached at
            # ``done`` itself, a run going on then, is found there again
            # only to the rounding of the time's arithmetic.)
            (median,) = lost.percentiles(float(total), [0.5])
            return median is not None and median <= when + 1e-6

        return base + lost.largest(when, reached)


class _BoundUsage(_BoundMeter):
    """An interval by use, counted on from a reading."""

    def __init__(self, limit, forecast, last, index, start, name) -> None:
        super().__init__(limit, forecast, start, name)
        self.amount = limit.usage.amount
        # The reading its dues are counted from, and how many intervals on
        # from it the first is (0: at a first reading of its own); from
        # then on, how many on the pending one is.
        self.last, self.least, self.index = last, index, index
        # How many times it has still to fall due (None: without end).
        self.left: Optional[int] = None
        if limit.usage.count is not None:
            before = limit.usage._times_by(last) if index else 0
            self.left = limit.usage.count - before

    def _due(self, target: float):
        if self.left is not None and self.left <= 0:
            self.pending = None
            return None
        return super()._due(target)

    def begin(self, due) -> None:
        f, self.index, self.least = self.forecast, 0, 0
        if due.meter == self.meter:
            self.last = due.reading
            self._due(self.last)
            return
        self.pending = due
        if due.moment > f.end.replace(tzinfo=None):
            return
        if due.reading is None and due.moment.date() < f.start.date():
            raise ValueError(
                f"Task {self.name!r} is first due on {due.moment.date()} "
                "(first_due=), before the usage forecast starts, so what "
                f"meter {self.meter!r} read then is not known: forecast from "
                "that date, or give last_done= and last_done_reading= once "
                "it is done."
            )
        self.last, self.reads = f.at(self._known(due.moment))[self.meter], True

    def first(self, last_done):
        # Refused before any work where the interval is under _FINEST of
        # the larger of the last reading and the meter at the period's
        # start (at a few last bits, each due rounded to a bit or two of
        # it, and a period held millions of them).
        f = self.forecast
        moment = datetime.combine(self.start, datetime.min.time())
        t = (f._clock.instant(moment, "day") - f._origin).total_seconds()
        t = min(max(t, f._start_s), f._end_s)
        size = max(abs(self.last), abs(float(f._at_s(self.meter, t, 0))))
        if self.amount < size * _FINEST:
            raise ValueError(
                f"Task {self.name!r} has an interval ({self.limit.key}=) of "
                f"{self.amount:g} ({self.meter}), under 2**-40 of a reading "
                f"of {size:g}: give a larger interval, or readings counted "
                "from a nearer zero."
            )
        return self._due(self.last + self.index * self.amount)

    def resume(self, task):
        base = task._read_due(self.meter)
        if base is None:
            return self.first(None)
        used, near = self.last - base, ROUNDED * abs(base)
        if task.last_due and task.last_done:
            days = (task.last_done - task.last_due).days
        elif self.window.by_days:
            raise _unknown(
                self.name,
                "last_due= and last_done=, the dates, as its window is in "
                "days",
            )
        else:  # (on the day only: on time, or not)
            days = int(used > near) - int(used < -near)
        # (A share of an interval by use is an amount of use: no date.)
        place = self.window.place(date.min, days, used, near)
        if self.left is not None:
            self.left = self.limit.usage.count - self.limit.usage._times_by(
                base
            )
        if place == 0 or (place > 0 and self.limit.resets == "due"):
            on = math.floor(used / self.amount + 1e-9) + 1
            self.last, self.index = base, max(on, 1)
            self._pass(self.index - 1)
        return self._due(self.last + self.index * self.amount)

    def after(self, at, due):
        f = self.forecast
        done, mine = self._known(at.moment), due.limit == self.limit.key
        try:
            reading = f._read_when(self.meter, replace(at, moment=done))
            keeps = _keeps(self, at)
        except ValueError:
            return None  # done after the forecast ends
        lost = self._lost()
        reached = self.moment is not None and self.moment <= done
        if not keeps:
            self._pass(int(reached or mine))
        if lost and not keeps:
            # Reset, it counts on from the reading it met: the most it had
            # reached by when it was done (by when()'s own rule), which is
            # one of the totals the runs may have made by then.
            target = self._met(done) + self.amount
            nxt = self._due(target)
            # (A due reached by then all the same, in rounding: passed.)
            while nxt is not None and _by(f, nxt.moment, done):
                target = self._on(target)
                nxt = self._due(target)
            return nxt
        if not keeps:
            if self.moment == done and self.reads:
                # Done as its own due fell, so at that due's reading (the
                # meter, read back at a moment rounded to the microsecond,
                # may be just short of it): one more interval on.
                self.index += 1
                return self._due(self.last + self.index * self.amount)
            self.last, self.index = reading, 1
            return self._due(self._on(reading))
        # On fixed readings: the first due on from the reading (where whole
        # runs are lost, the reading on a date is uncertain, and the
        # expected one may be past what the task met: on from its own due,
        # the dues it met passed over below).
        if lost:
            # (From the most it had reached by then, by when()'s rule, so
            # that an overdue task does not walk every due between.)
            met = np.floor((self._met(done) - self.last) / self.amount)
            k = max(self.index, int(met))
        else:
            k = int(np.floor((reading - self.last) / self.amount + 1e-9)) + 1
        if reached or (keeps and self.limit.resets):
            # Its own due reached by when the task was done (whichever
            # limit set the date) was met: on from its index, which the
            # meter read back there may not reach (its moment rounded to
            # the microsecond, or a reading a few last bits long).
            k = max(k, self.index + 1)
        self._pass(max(k, self.least) - self.index)
        self.index = max(k, self.least)
        nxt = self._due(self.last + self.index * self.amount)
        # Where whole runs are lost, on fixed readings, a due reached by
        # when the task was done (by when()'s own rule, its median at or
        # before then: an overdue task done at the start, or late at a
        # visit, met more than the expected reading) was met by it: on
        # to the first not reached.
        while lost and nxt is not None and _by(f, nxt.moment, done):
            self._pass(1)
            self.index += 1
            nxt = self._due(self.last + self.index * self.amount)
        return nxt

    def skip(self):
        self._pass(1)
        self.index += 1
        return self._due(self.last + self.index * self.amount)

    def restart(self, at, given, past):
        self.last, self.index, self.least = self._restarted_at(at, given), 1, 1
        if self.left is not None:
            self.left = self.limit.usage.count - past
        return self._due(self.last + self.amount)

    def _pass(self, times: int) -> None:
        """So many of the times it falls due are over."""
        if self.left is not None:
            self.left -= times

    def _on(self, target: float) -> float:
        """The next reading an interval on, refused where the interval is
        too small to move a reading this large."""
        moved = target + self.amount
        if not moved > target:
            raise ValueError(
                f"An interval of {self.amount:g} does not move a reading of "
                f"{target:g} ({self.meter}): give a larger interval, or "
                "readings counted from a nearer zero."
            )
        return moved


class _BoundReadings(_BoundMeter):
    """Given readings (``Usage.at``): the jobs still to do, each due at its
    reading or, where that is sooner, on its date."""

    def __init__(self, limit, forecast, last, start, name) -> None:
        super().__init__(limit, forecast, start, name)
        usage = limit.usage
        self.last = last or 0.0
        self.jobs = list(zip_longest(usage.readings, usage.by))

    def begin(self, due) -> None:
        self._next(self.last, None)

    def _next(self, reading: float, day: Optional[date]):
        """The first job that neither the meter at ``reading`` nor the date
        ``day`` has got to."""
        self.jobs = [
            (at, by)
            for at, by in self.jobs
            if at > reading and (by is None or day is None or by > day)
        ]
        if not self.jobs:
            self.pending = None
            return None
        at, by = self.jobs[0]
        due = self._due(at)
        if by is None or (due is not None and due.moment < _midnight(by)):
            return due
        self.pending = _Due(_midnight(by), self.limit.key)
        return self.pending

    def first(self, last_done):
        due = self._next(self.last, last_done and last_done.date())
        by = self.jobs[0][1] if self.jobs else None
        if last_done is None and self.last and by and by < self.start:
            raise ValueError(
                f"Task {self.name!r} was last done at {self.last:,.6g} "
                f"{self.meter}, which does not say whether that was the job "
                f"due on {by} (by=) at the latest: give last_done=, the "
                "date, too."
            )
        return due

    def skip(self):
        self.jobs.pop(0)
        return self._next(0.0, None)

    def restart(self, at, given, past):
        return self._next(self._restarted_at(at, given), at.moment.date())

    def after(self, at, due):
        f, done = self.forecast, at.moment
        if self.moment is not None and self.moment <= done:
            self.jobs.pop(0)  # its own (as in _BoundUsage.after)
        when = min(self._known(done), f.end.replace(tzinfo=None))
        if self._lost():
            reading = self._met(when)
        else:
            reading = f._read_when(self.meter, replace(at, moment=when))
        return self._next(reading, done.date())


def _knots(lines, jumps, origin: datetime, span: float):
    """A meter's running total as knots: times (seconds from ``origin``)
    and, for the middle, low and high maps, the totals there, each jump a
    pair of knots at one time (before and after)."""

    def s(t: datetime) -> float:
        return (t - origin).total_seconds()

    times = {0.0, span}
    for a, b, *_ in lines:
        times.update((s(a), s(b)))
    for t, _ in jumps:
        times.add(s(t))
    u = np.array(sorted(times))
    dr = np.zeros((3, len(u)))
    ja = np.zeros((3, len(u)))
    for a, b, *rates in lines:
        i, j = np.searchsorted(u, [s(a), s(b)])
        dr[:, i] += rates
        dr[:, j] -= rates
    for t, w in jumps:
        ja[:, np.searchsorted(u, s(t))] += w
    rate = running(dr)[:, :-1]
    # (One total of the jumps and what is run between them in turn, so that
    # it is the same at both ends of a time that nothing is run in.)
    steps = np.zeros((3, 2 * len(u)))
    steps[:, 1::2] = ja
    steps[:, 2::2] = rate * np.diff(u) / _HOUR_S
    return np.repeat(u, 2), running(steps)


def _value(t_knots, row, t, left: bool = False):
    """The running total at ``t`` (seconds; an array), right-continuous,
    or its left limit."""
    t = np.asarray(t, dtype=float)
    side: Literal["left", "right"] = "left" if left else "right"
    k = np.clip(
        np.searchsorted(t_knots, t, side=side) - 1, 0, len(t_knots) - 2
    )
    t0, t1 = t_knots[k], t_knots[k + 1]
    v0, v1 = row[k], row[k + 1]
    width = t1 - t0
    # (No width: the pair of knots at the first time, before what jumps
    # there, or the pair at the last, after it.)
    whole = 0.0 if left else 1.0
    frac = np.where(
        width > 0, (t - t0) / np.where(width > 0, width, 1.0), whole
    )
    frac = np.clip(frac, 0.0, 1.0)
    out = v0 + (v1 - v0) * frac
    return out


def _cross(t_knots, row, v: float) -> Optional[float]:
    """The first time (seconds) the running total reaches ``v``; None if
    it never does; -inf if it had at the first knot."""
    t = float(crossings(t_knots, row, np.array([v]))[0])
    return None if np.isnan(t) else t


def _least(reading):
    """The least total that reaches ``reading``: one that only rounding
    (``ROUNDED``) tells from it is at it."""
    return reading - ROUNDED * np.abs(reading)


def crossings(t_knots, row, values: np.ndarray) -> np.ndarray:
    """The first times (seconds) the running total reaches each of
    ``values``: NaN where it never does, -inf where it had at the first
    knot. One it stands at as a run ends is reached then, not as the next
    run starts (see ``_least``)."""
    values = np.asarray(values, dtype=float)
    k = np.searchsorted(row, _least(values), side="left")
    out = np.full(values.shape, np.nan)
    out[k == 0] = -np.inf
    inside = (k > 0) & (k < len(row))
    k = k[inside]
    t0, t1, v0, v1 = t_knots[k - 1], t_knots[k], row[k - 1], row[k]
    share = np.clip((values[inside] - v0) / (v1 - v0), 0.0, 1.0)
    # (Between two knots at one time, a jump: at that time.)
    out[inside] = t0 + share * (t1 - t0)
    return out


#: The percentiles of the moment a meter reaches a reading where whole runs
#: are lost: the 5th, the median and the 95th (90% of outcomes,
#: two-sided).
LOST_PERCENTILES = (0.05, 0.5, 0.95)

#: The most distinct totals of the runs gone ahead worked out at once.
_MOST_TOTALS = 2_000_000

_US = 1_000_000  # microseconds a second


class _LostRuns:
    """The hours of a plan that loses whole runs: what it runs for sure
    (rates, all the time) and its planned runs, each going ahead with its
    chance, independently. ``percentiles`` gives the moments the hours
    reach a reading at given chances, exactly: the total of the runs gone
    ahead before a moment has a distribution worked out run by run (a
    negative binomial where the runs are alike).

    The runs are folded in once, from ``origin`` (when the hours were
    read) to ``end``, on the first reading asked for (a forecast that is
    only read costs nothing more). The total of the runs over is kept
    whole only at some run ends (``_Kept``: its totals, and its chance at
    or above each, its sums from the top), and each interval between two
    knots (a run's start or end, a bend of the sure hours) keeps the
    small distribution of the runs over since the last kept one, the run
    going on in it and the hours either side: the total by then is the
    sum of the two, so the chance it reaches a reading is a sum over the
    small one's totals of the kept one's chance at or above what is left,
    each found by halving. A total is kept again once the small one has
    more totals than the square root of the kept one's, which balances
    the memory (the kept totals) against a reading's work (the small
    one's). Every reading is answered from those, its interval found by
    halving (the chance a reading is reached by a moment only grows)."""

    def __init__(self, sure_t, sure_v, runs, origin: float, end: float):
        self.sure_t, self.sure_v = sure_t, sure_v
        self.origin, self.end = origin, end
        self._given = runs
        self._steps: Optional[List[tuple]] = None

    @property
    def steps(self) -> List[tuple]:
        if self._steps is None:
            self._steps = self._fold(self._given)
        return self._steps

    def _fold(self, runs) -> List[tuple]:
        origin, end, sure_t = self.origin, self.end, self.sure_t
        groups: Dict[object, list] = {}
        for a, b, chance, key in runs:
            if b > origin and a < end:
                groups.setdefault(key, [chance, []])[1].append(
                    (max(a, origin), min(b, end))
                )
        order = sorted(groups.values(), key=lambda g: g[1][0][0])
        times = {origin, end}
        for _, spans in order:
            for a, b in spans:
                times.update((a, b))
        times.update(t for t in sure_t if origin < t < end)
        knots = sorted(times)
        base = self._sure(origin)
        nothing = (np.zeros(1, dtype=np.int64), np.ones(1))
        whole = since = nothing  # microseconds of running, and chances
        kept = _Kept(*whole)
        steps: List[tuple] = []
        g = 0
        for k0, k1 in zip(knots, knots[1:]):
            while g < len(order) and order[g][1][-1][1] <= k0:
                chance, spans = order[g]
                length = sum(round((b - a) * _US) for a, b in spans)
                whole = _merged(*whole, length, chance)
                since = _merged(*since, length, chance)
                if since[0].size ** 2 > whole[0].size:
                    kept, since = _Kept(*whole), nothing
                g += 1
            running, done = 0.0, (0.0, 0.0)
            if g < len(order) and order[g][1][0][0] <= k0:
                running, spans = order[g]
                done = tuple(
                    sum(max(0.0, min(b, t) - a) for a, b in spans) / _HOUR_S
                    for t in (k0, k1)
                )
            sure = (self._sure(k0) - base, self._sure(k1) - base)
            steps.append((k0, k1, kept, since, running, done, sure))
        return steps

    def _sure(self, t: float) -> float:
        return float(_value(self.sure_t, self.sure_v, t))

    @staticmethod
    def _first(need: float, more: float, most: int) -> int:
        """The least total of the runs over (microseconds, at most
        ``most``, the largest they can make) that, with ``more`` hours,
        reaches ``need``, or ``most + 1`` where none does: every reading's
        test, ``need - hours - tolerance <= more``, which only grows with
        the total. Found from the total the hours give, by doubling steps
        to a bracket and then halving it."""
        tolerance = 1e-9 * max(1.0, abs(need))

        def reaches(total: int) -> bool:
            return need - total / (_US * _HOUR_S) - tolerance <= more

        if not reaches(most):
            return most + 1
        guess = (need - tolerance - more) * _US * _HOUR_S
        guess = min(max(math.ceil(guess), 0), most) if guess > 0 else 0
        # reaches(high), and not reaches(low) (low = -1: none below 0)
        low, high, step = -1, most, 1
        if reaches(guess):
            high = guess
            while high - step >= 0 and reaches(high - step):
                high, step = high - step, 2 * step
            low = max(high - step, -1)
        else:
            low = guess
            while low + step < most and not reaches(low + step):
                low, step = low + step, 2 * step
            high = min(low + step, most)
        while high - low > 1:
            middle = (low + high) // 2
            if reaches(middle):
                high = middle
            else:
                low = middle
        return high

    @staticmethod
    def _above(kept: "_Kept", since, total: int) -> float:
        """The chance the runs over make ``total`` or more."""
        xs, px = since
        return float(px @ kept.above[np.searchsorted(kept.totals, total - xs)])

    def _chance(self, step, need: float) -> float:
        """The chance ``need`` is reached by the end of ``step``."""
        _, _, kept, since, running, done, sure = step
        chance = 0.0
        for weight, more in ((running, done[1]), (1.0 - running, 0.0)):
            if weight != 0.0:
                first = self._first(need, more + sure[1], kept.most(since))
                chance += self._above(kept, since, first) * weight
        return chance

    def _moment(self, step, need: float, q: float) -> float:
        """The first moment in ``step`` by which ``need`` is reached with
        chance ``q``: a total reaches it by the step's start, or in it as
        the hours run (linear between its ends), or not."""
        k0, k1, kept, since, running, done, sure = step
        xs, px = since
        moments, weights = [np.array([k0])], [0.0]
        for weight, more in ((running, done), (1.0 - running, (0.0, 0.0))):
            if weight == 0.0:
                continue
            f0, f1 = more[0] + sure[0], more[1] + sure[1]
            first = self._first(need, f0, kept.most(since))
            weights[0] += self._above(kept, since, first) * weight
            if not f1 > f0:
                continue
            # The totals that reach it in the step: from where it is
            # reached by the step's end to where it is by its start.
            lo = np.searchsorted(
                kept.totals, self._first(need, f1, kept.most(since)) - xs
            )
            hi = np.searchsorted(kept.totals, first - xs)
            for x, p, i, j in zip(xs, px, lo, hi):
                gap = need - (kept.totals[i:j] + x) / (_US * _HOUR_S)
                moments.append(
                    np.clip(k0 + (gap - f0) * (k1 - k0) / (f1 - f0), k0, k1)
                )
                weights.append(kept.chances[i:j] * (p * weight))
        moment = np.concatenate(moments)
        weight = np.concatenate([np.atleast_1d(w) for w in weights])
        order = np.argsort(moment, kind="stable")
        cum = np.cumsum(weight[order])
        i = min(int(np.searchsorted(cum, q)), cum.size - 1)
        return float(moment[order][i])

    def largest(self, t: float, test) -> float:
        """The largest of the hours the runs may have made from the origin
        by ``t`` (seconds), each total with a chance, that passes ``test``
        (which every smaller one passes too); the smallest where none
        does. Found by halving the kept totals with one of the step's own
        added, and then the totals between the two it falls between."""
        steps = self.steps
        starts = [step[0] for step in steps]
        i = int(np.searchsorted(starts, t, side="right")) - 1
        k0, k1, kept, since, running, done, sure = steps[max(i, 0)]
        x = 0.0 if k1 <= k0 else min(max((t - k0) / (k1 - k0), 0.0), 1.0)
        at_sure = sure[0] + x * (sure[1] - sure[0])
        at_done = done[0] + x * (done[1] - done[0])
        offsets = [] if running >= 1.0 else [at_sure]
        if running > 0.0:
            offsets.append(at_sure + at_done)
        xs, px = since
        xs = xs[px > 0.0]
        live = kept.totals[kept.chances > 0.0]

        def hours(total, offset):
            return total / (_US * _HOUR_S) + offset

        def between(low, high):  # every total with a chance in [low, high)
            out = [
                live[
                    np.searchsorted(live, low - x) : np.searchsorted(
                        live, high - x
                    )
                ]
                + x
                for x in xs
            ]
            return np.unique(np.concatenate(out))

        best = None
        for offset in offsets:

            def passes(total):
                return test(hours(total, offset))

            # The kept totals with the first of the step's own added, then
            # every total between the last that passes and the next.
            row = live + xs[0]
            low, high = 0, row.size
            while low < high:
                middle = (low + high) // 2
                if passes(row[middle]):
                    low = middle + 1
                else:
                    high = middle
            near = between(
                row[low - 1] if low else -np.inf,
                row[low] if low < row.size else np.inf,
            )
            low, high = 0, near.size
            while low < high:
                middle = (low + high) // 2
                if passes(near[middle]):
                    low = middle + 1
                else:
                    high = middle
            if low:
                found = hours(near[low - 1], offset)
                best = found if best is None else max(best, found)
        if best is not None:
            return float(best)
        return float(
            min(hours(live[0] + xs.min(), offset) for offset in offsets)
        )

    def percentiles(self, need: float, qs) -> List[Optional[float]]:
        """The first moments (seconds) by which the hours run from the
        origin reach ``need`` with each chance in ``qs``; None past the
        end."""
        steps = self.steps
        out: List[Optional[float]] = []
        for q in qs:
            lo, hi = 0, len(steps)
            while lo < hi:  # the first step by whose end the chance is q
                mid = (lo + hi) // 2
                if self._chance(steps[mid], need) >= q:
                    hi = mid
                else:
                    lo = mid + 1
            out.append(
                None if lo == len(steps) else self._moment(steps[lo], need, q)
            )
        return out


class _Kept:
    """The distribution of the total of the runs over, kept whole: its
    totals (microseconds, increasing), their chances, and the chance at
    or above each (and 0 past the last)."""

    def __init__(self, totals: np.ndarray, chances: np.ndarray):
        self.totals, self.chances = totals, chances
        self.above = np.append(np.cumsum(chances[::-1])[::-1], 0.0)

    def most(self, since) -> int:
        """The largest total the runs over can make, with ``since``'s."""
        return int(self.totals[-1]) + int(since[0][-1])


def _merged(totals: np.ndarray, chances: np.ndarray, length: int, chance):
    """The distribution of a total (``totals``, increasing, and their
    ``chances``) with a run of ``length`` that goes ahead with
    ``chance``: the totals with and without it merged, as two increasing
    lists are, equal totals' chances added."""
    both = np.concatenate([totals, totals + length])
    order = np.argsort(both, kind="stable")  # two increasing runs: linear
    both = both[order]
    weights = np.concatenate([chances * (1 - chance), chances * chance])
    first = np.flatnonzero(np.append(True, both[1:] != both[:-1]))
    if first.size > _MOST_TOTALS:
        raise NotImplementedError(
            "The runs gone ahead could add up to more than "
            f"{_MOST_TOTALS:,} different totals (runs of many different "
            "lengths): too many to work out when the hours reach a reading "
            "with whole runs lost. Count the running as an expected value "
            "(lost='hours')."
        )
    return both[first], np.add.reduceat(weights[order], first)


class UsageForecast:
    """The map between moments and meter readings from a duty plan (see the
    module's notes). Made by ``DutyPlan.forecast``, or
    ``UsageForecast.calendar`` with no plan.

    Attributes
    ----------
    start, end, read_at : datetime
        The forecast's span and when its readings were taken, as the
        site's wall-clock times (with the zone, when the plan has one).
    time_zone : str or None
    meters : tuple of str
    readings : dict
        The readings it is anchored on.
    fill : str
        How a background rate filled periods specific parts covered in
        part (``DutyPlan``'s ``fill``).
    stretches : tuple of Stretch
        Which layer each stretch of the forecast came from.
    notes : tuple of str
        What the forecast assumed: meters not read, times that don't
        exist or happen twice, stretches with no plan.
    plan : DutyPlan
    """

    def __init__(
        self,
        plan,
        clock_,
        start,
        end,
        origin,
        span,
        read_s,
        maps,
        runs,
        stretches,
        readings,
        notes,
        lost=None,
    ) -> None:
        self.plan = plan
        self._lost = lost  # a _LostRuns where whole runs are lost
        self._clock = clock_
        self._origin = origin
        self._span = span
        self._start_s = (start - origin).total_seconds()
        self._read_s = float(read_s)
        self._end_s = (end - origin).total_seconds()
        self._maps = maps  # meter -> (t_knots, values (3, K))
        self._runs = runs
        self._stretches = stretches
        self.start = clock_.local(start)
        self.end = clock_.local(end)
        self.read_at = clock_.local(origin + timedelta(seconds=read_s))
        self.time_zone = clock_.name
        self.meters = tuple(maps)
        self.readings = dict(readings)
        self.fill = plan.fill
        self.notes = tuple(notes)
        self.stretches = tuple(
            Stretch(
                clock_.local(st.begin),
                clock_.local(st.end),
                st.layer,
                (
                    "not running (no plan)"
                    if st.part is None
                    else st.part.describe()
                ),
                st.part is None or st.part.runs_kind,
            )
            for st in stretches
        )

    @classmethod
    def calendar(
        cls,
        start,
        end,
        readings: Optional[Dict[str, float]] = None,
        read_at=None,
        time_zone: Optional[str] = None,
    ) -> "UsageForecast":
        """The identity map, for when there is no duty plan: calendar time
        is operating time (as for a life fitted in calendar days), so
        ``"hours"`` counts every real hour.

        Examples
        --------
        >>> from repyability.schedule import UsageForecast
        >>> usage = UsageForecast.calendar("2027-01-01", "2027-02-01")
        >>> usage.at("2027-01-02")["hours"]
        24.0
        """
        return DutyPlan(Continuous(), time_zone=time_zone).forecast(
            start, end, readings=readings, read_at=read_at
        )

    def __repr__(self) -> str:
        return (
            f"UsageForecast({self.start} to {self.end}, meters "
            f"{list(self.meters)}: {self.describe()})"
        )

    # -- helpers -------------------------------------------------------------

    def _seconds(self, moment, name: str = "moment") -> float:
        t = (self._clock.instant(moment, name) - self._origin).total_seconds()
        if not -1e-6 <= t <= self._span + 1e-6:
            raise ValueError(
                f"{name} {moment} is outside the forecast (from "
                f"{self.start} to {self.end}): make the forecast longer."
            )
        return min(max(t, 0.0), self._span)

    def _moment(self, t: Optional[float]) -> Optional[datetime]:
        if t is None or not np.isfinite(t):
            return None
        return self._clock.local(self._origin + timedelta(seconds=float(t)))

    def _map(self, meter: str):
        if meter not in self._maps:
            raise ValueError(
                f"The plan has no meter {meter!r}; it has "
                f"{', '.join(map(repr, self.meters))}."
            )
        return self._maps[meter]

    def _stretch_at(self, t: float):
        for st in self._stretches:
            b = (st.begin - self._origin).total_seconds()
            e = (st.end - self._origin).total_seconds()
            if b <= t < e:
                return st
        return self._stretches[-1] if self._stretches else None

    def _at_s(self, meter: str, t, row: int = 0, left: bool = False):
        knots, values = self._map(meter)
        return _value(knots, values[row], t, left)

    def _stood(self, meter: str, t: np.ndarray) -> np.ndarray:
        """Whether ``meter`` stands still just before each time ``t``
        (seconds): what falls due at its reading then fell due before."""
        knots, values = self._map(meter)
        k = np.clip(np.searchsorted(knots, t), 1, len(knots) - 1)
        return values[0][k] == values[0][k - 1]

    def _steps(self, meter: str, reading: float) -> bool:
        """Whether ``meter`` gets to ``reading`` in a step (a run's start,
        or what a run uses at once), which may take it past."""
        knots, values = self._map(meter)
        k = int(np.searchsorted(values[0], _least(reading)))
        return 0 < k < len(knots) and bool(knots[k] == knots[k - 1])

    def _last_at(self, meter: str, reading: float) -> datetime:
        """The last moment ``meter`` reads ``reading`` or less, as local
        time: the forecast's end where it never reads more."""
        knots, values = self._map(meter)
        row, most = values[0], reading + ROUNDED * abs(reading)
        k = int(np.searchsorted(row, most, side="right"))
        if k == 0:
            t = self._start_s
        elif k == len(row):
            t = self._end_s
        else:
            share = (reading - row[k - 1]) / (row[k] - row[k - 1])
            t = knots[k - 1] + max(share, 0.0) * (knots[k] - knots[k - 1])
        at = self._moment(min(max(t, self._start_s), self._end_s))
        assert at is not None
        return at

    def _read_when(self, meter: str, done) -> float:
        """What ``meter`` read when something was done (a ``_task._Done``):
        exactly, where it was done as that meter got to a reading."""
        if done.meter == meter and done.forecast is self:
            return done.reading
        return self.at(done.moment)[meter]

    # -- readings and crossings ----------------------------------------------

    def at(self, moment) -> Readings:
        """Each meter's reading at ``moment`` (a run starting then counts
        its start).

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Shifts
        >>> pump = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
        >>> usage = pump.forecast(
        ...     "2026-11-16", "2027-12-01", readings={"hours": 12_340}
        ... )
        >>> usage.at("2027-01-01")["hours"]
        12884.0
        """
        t = self._seconds(moment)
        rows = [
            {m: float(self._at_s(m, t, r)) for m in self.meters}
            for r in range(3)
        ]
        st = self._stretch_at(t)
        return Readings(
            self._moment(t),
            rows[0],
            rows[1],
            rows[2],
            st.layer if st else None,
        )

    def _crossing(self, meter: str, reading: float, after: float) -> Crossing:
        knots, values = self._map(meter)
        times = [_cross(knots, values[r], reading) for r in range(3)]
        start_value = float(_value(knots, values[0], after))
        already = bool(start_value >= _least(reading))
        if self._lost is not None and self._by_runs(meter):
            # Reached by ``after`` where its chance by then is at least a
            # half (the median is then at or before it), not by the
            # expected reading, as the moment is the median.
            median, *_ = times = self._lost_times(meter, reading, after)
            already = median is not None and median <= after
            times = [None if t is None else max(t, after) for t in times]
        t = times[0]
        moment = None if already or t is None else t
        st = self._stretch_at(moment) if moment is not None else None
        before = after_stop = None
        if moment is not None and st is not None and st.part is not None:
            if st.part.runs_kind:
                before, after_stop = self._stops(moment)
        exact = (
            moment is not None
            and (st is None or st.part is None or st.part.runs_kind)
            and (times[1] == times[2] or self._lost is not None)
        )

        def bound(x):
            return None if already or x is None else self._moment(x)

        return Crossing(
            meter=meter,
            reading=float(reading),
            moment=self._moment(moment),
            earliest=bound(times[2]),
            latest=bound(times[1]),
            last_stop_before=self._moment(before),
            next_stop_after=self._moment(after_stop),
            layer=None if st is None else st.layer,
            exact=bool(exact),
            already_reached=bool(already),
        )

    def _by_runs(self, meter: str) -> bool:
        """Whether ``meter`` moves with the runs (so is uncertain where
        whole runs are lost); a meter of a sure rate's own is not."""
        plan = self.plan
        return meter in ("hours", "starts") or (
            meter in plan.per_hour or meter in plan.per_run
        )

    def _lost_times(self, meter: str, reading: float, after: float):
        """Where whole runs are lost: the median moment the meter reaches
        ``reading`` and its 95th and 5th percentiles (the order of the
        middle, low and high maps' moments). The runs go ahead or not
        from when the hours were read (or the start, unread). The moments
        are as they are: the caller takes the reading as reached by
        ``after`` (where the search starts) where the median is at or
        before it, and moves an earlier moment to it."""
        if meter != "hours":
            raise NotImplementedError(
                f"When meter {meter!r} reaches a reading is not worked out "
                "where whole runs are lost (lost='runs'): only the hours' "
                "(and a meter of a Rate of its own). Count the running as an "
                "expected value (lost='hours')."
            )
        knots, values = self._map(meter)
        lost = self._lost
        need = reading - float(_value(knots, values[0], lost.origin))
        low, middle, high = lost.percentiles(need, LOST_PERCENTILES)
        return [middle, high, low]

    def _stops(self, t: float):
        """The last stop before ``t`` and the next stop at or after it, for
        a moment in a run (seconds)."""
        ons = self._runs[0]
        i = int(np.searchsorted(ons, t, side="right")) - 1
        if i < 0 or t > self._runs[1][i]:
            return None, None
        after = self._runs[2][i]
        before = None
        for j in range(i - 1, -1, -1):
            stop = self._runs[2][j]
            if stop is not None and stop <= ons[i]:
                before = stop
                break
        return before, after

    def when(self, **reading) -> Crossing:
        """When a meter reaches a reading, such as ``when(hours=14_000)``,
        searching from the forecast's start.

        A moment in a run comes with the stop before and after it, since a
        task due mid-run is done while the equipment is off.

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Runs
        >>> run = Runs([("2026-11-14 12:31", "2026-11-15 03:27")])
        >>> usage = DutyPlan(run).forecast(
        ...     "2026-11-14", "2026-11-16", readings={"hours": 486.2}
        ... )
        >>> crossing = usage.when(hours=500)
        >>> str(crossing.moment), str(crossing.next_stop_after)
        ('2026-11-15 02:19:00', '2026-11-15 03:27:00')
        """
        if len(reading) != 1:
            raise TypeError(
                "when takes one meter and its reading, such as "
                f"when(hours=14_000); got {sorted(reading)}."
            )
        ((meter, value),) = reading.items()
        value = nonnegative(value, f"The reading of meter {meter!r}")
        return self._crossing(meter, value, self._start_s)

    def due(
        self,
        every: Usage,
        last_done_reading: Optional[float] = None,
        start=None,
        end=None,
    ) -> UsageDue:
        """When a limit by use falls due from ``start`` to ``end`` (the
        forecast's by default): at the readings ``last_done_reading +
        every``, ``+ 2 * every``, ... (each due counted from the one before,
        as when every task is done when it falls due). One with a
        ``first`` reading, for a task never done (``last_done_reading``
        None or 0), falls due at that, then every interval on from it.

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Shifts, Usage
        >>> pump = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
        >>> usage = pump.forecast(
        ...     "2026-11-16", "2027-12-01", readings={"hours": 12_340}
        ... )
        >>> [str(m) for m in usage.due(Usage(2000, "hours"), 12_000).moments]
        ['2027-04-08 18:00:00', '2027-09-30 18:00:00']
        """
        if not isinstance(every, Usage):
            raise TypeError(
                f"every must be a Usage, such as Usage(2000, 'hours'); got "
                f"{every!r}."
            )
        if every.by:
            raise ValueError(
                "A limit with dates of its own (by=) is a task's: ask "
                "Task(name, every=...).due(start, end, usage=...)."
            )
        last = last_done_reading
        if last is not None or not (every.readings or every.first):
            last = nonnegative(last, "last_done_reading")
        a = self._start_s if start is None else self._seconds(start, "start")
        b = self._end_s if end is None else self._seconds(end, "end")
        knots, values = self._map(every.meter)
        top = float(values[0][-1])
        crossings: List[Crossing] = []
        overdue = False
        for target in every._targets(last):
            # (Where whole runs are lost, a reading's median can be past the
            # expected readings' last: search until one is not reached.)
            if target > top + 1e-9 and crossings and self._lost is None:
                break
            c = self._crossing(every.meter, target, a)
            if c.already_reached:
                if not crossings and not overdue:
                    overdue = True
                    crossings.append(c)
                continue
            if c.moment is None:
                break
            t = (
                self._clock.instant(c.moment, "m") - self._origin
            ).total_seconds()
            if t > b + 1e-6:
                break
            if every.until is not None and c.moment.date() > every.until:
                break
            crossings.append(c)
        return UsageDue(
            meter=every.meter,
            every=every.amount,
            last_done_reading=last,
            readings=tuple(c.reading for c in crossings),
            moments=tuple(c.moment for c in crossings),
            earliest=tuple(c.earliest for c in crossings),
            latest=tuple(c.latest for c in crossings),
            last_stops_before=tuple(c.last_stop_before for c in crossings),
            next_stops_after=tuple(c.next_stop_after for c in crossings),
            layers=tuple(c.layer for c in crossings),
            exact=tuple(c.exact for c in crossings),
            overdue=overdue,
            count=len(crossings),
        )

    # -- periods, model time, duty -------------------------------------------

    def by_period(self, period: str = "month", *, year_start=1) -> PeriodUsage:
        """Each meter's amount in each calendar period at the site:
        ``"day"``, ``"week"`` (Monday to Sunday), ``"month"``,
        ``"quarter"`` or ``"year"``, years and quarters starting in the
        month ``year_start`` (1 to 12 or a name: ``7`` for a financial
        year from 1 July; by default 1, the calendar year; a financial
        year is named by the year it ends in, July 2026 to June 2027 being
        2027, and its quarters belong to that year). The amounts of a
        span's periods add up to the readings' change over it. A run
        counts its start in the period it starts in, one that starts just
        as the period does included (the reading at that moment has it).

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Shifts
        >>> pump = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
        >>> usage = pump.forecast(
        ...     "2026-11-16", "2027-12-01", readings={"hours": 12_340}
        ... )
        >>> usage.by_period("month").usage["hours"][:3]
        (176.0, 368.0, 336.0)
        """
        if period not in CALENDAR_PERIODS:
            raise ValueError(
                "period must be one of "
                f"{', '.join(map(repr, CALENDAR_PERIODS))}; got {period!r}."
            )
        year_start = year_start_month(year_start)
        start = self._origin + timedelta(seconds=self._start_s)
        end = self._origin + timedelta(seconds=self._end_s)
        bounds = self._clock.period_bounds(start, end, period, year_start)
        bounds = [start] + [t for t in bounds if start < t < end] + [end]
        secs = np.array([(t - self._origin).total_seconds() for t in bounds])
        usage, low, high, at_end = {}, {}, {}, {}
        for m in self.meters:
            rows = [self._at_s(m, secs, r, left=True) for r in range(3)]
            usage[m] = tuple(float(x) for x in np.diff(rows[0]))
            low[m] = tuple(float(x) for x in np.diff(rows[1]))
            high[m] = tuple(float(x) for x in np.diff(rows[2]))
            at_end[m] = tuple(float(x) for x in rows[0][1:])
        return PeriodUsage(
            period=period,
            starts=tuple(self._clock.local(t) for t in bounds[:-1]),
            ends=tuple(self._clock.local(t) for t in bounds[1:]),
            usage=usage,
            low=low,
            high=high,
            at_end=at_end,
        )

    def _unit(self, unit: str) -> float:
        if unit not in UNITS:
            raise ValueError(
                f"unit must be one of {', '.join(map(repr, UNITS))}; got "
                f"{unit!r}."
            )
        return UNITS[unit]

    def reading(self, unit: str) -> Tuple[str, float]:
        """The meter a life counted in ``unit`` is read from, and how many
        of the meter's units make one of ``unit``: ``("hours", 24.0)`` for
        a life in days. A unit of time reads the operating hours; a unit
        of use (``"km"``, ``"miles"``, ``"cycles"``, ``"starts"``, or any
        meter of the plan's own, such as ``"tonnes"``) reads the plan's
        meter of that name, or one of the same kind in another unit (km
        and miles convert). A unit of another kind is refused, saying
        why: a distance is not read from hours.

        Parameters
        ----------
        unit : str
            The unit the life was fitted in.

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Rate
        >>> truck = DutyPlan(Rate(400, per="day", meter="km"))
        >>> usage = truck.forecast("2027-01-01", "2027-02-01")
        >>> usage.reading("miles")
        ('km', 1.609344)
        """
        if not isinstance(unit, str) or not unit:
            raise ValueError(f"unit must name a unit; got {unit!r}.")
        if unit in UNITS:
            return "hours", UNITS[unit]
        named = use_unit(unit) or unit
        if named in self._maps:
            return named, 1.0
        meters = ", ".join(map(repr, self.meters))
        kind = USE_UNITS.get(named)
        if kind is not None:
            for meter in self.meters:
                theirs = USE_UNITS.get(use_unit(meter) or meter)
                if theirs is not None and theirs[0] == kind[0]:
                    return meter, kind[1] / theirs[1]
        if time_unit(unit) is not None:
            raise ValueError(
                f"unit {unit!r} is a unit of time: give it as one of "
                f"{', '.join(map(repr, UNITS))}."
            )
        what = f"a {kind[0]}" if kind is not None else f"{unit!r}"
        if kind is not None and kind[0] in ("cycles", "starts"):
            what = f"a count of {kind[0]}"
        raise ValueError(
            f"The life is counted in {unit!r}, and the duty plan has no "
            f"meter of it (its meters are {meters}): {what} cannot be read "
            "from operating hours. Give the plan the meter: a Rate(..., "
            f"meter={named!r}), or per_hour= or per_run= on its runs."
        )

    def model_time(self, moments, unit: str = "hours"):
        """Operating time (or use) from the forecast's start to each
        moment, in ``unit`` (the unit a model's life was fitted in): how a
        model in operating time is reached from dates. A unit of use
        (``"km"``, ``"cycles"``) is read from the plan's meter of it (see
        ``reading``); a run that starts just at a moment counts its start
        after it, as in ``by_period``. A moment or a sequence (an array
        back).

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Shifts
        >>> pump = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
        >>> usage = pump.forecast("2026-11-16", "2027-12-01")
        >>> usage.model_time("2026-11-23")
        80.0
        """
        meter, scale = self.reading(unit)
        single = isinstance(moments, (str, datetime)) or not hasattr(
            moments, "__iter__"
        )
        given = [moments] if single else list(moments)
        t = np.array([self._seconds(m) for m in given])
        values = self._since_start(meter, t) / scale
        return float(values[0]) if single else values

    def _since_start(self, meter: str, t: np.ndarray) -> np.ndarray:
        """What ``meter`` runs from the forecast's start to each time ``t``
        (seconds): a start at the start counts, one at ``t`` does not."""
        base = self._at_s(meter, self._start_s, left=True)
        return self._at_s(meter, t, left=True) - base

    def moment(
        self, model_time: float, unit: str = "hours"
    ) -> Optional[datetime]:
        """The first moment operating time (or use) since the start
        reaches ``model_time`` (in ``unit``, as ``model_time`` reads it);
        None past the forecast. The inverse of ``model_time`` wherever the
        equipment is running."""
        mt = nonnegative(model_time, "model_time")
        meter, scale = self.reading(unit)
        knots, values = self._map(meter)
        base = float(_value(knots, values[0], self._start_s, left=True))
        if mt == 0.0:
            return self._moment(self._start_s)
        t = _cross(knots, values[0], base + mt * scale)
        return self._moment(t)

    def duty(self, start=None, end=None) -> float:
        """The share of the time running from ``start`` to ``end`` (the
        forecast's span by default): what a ``RepairableRBD`` block's
        ``"duty"`` takes."""
        a = self._start_s if start is None else self._seconds(start, "start")
        b = self._end_s if end is None else self._seconds(end, "end")
        if b <= a:
            raise ValueError("end must be after start.")
        hours = self._at_s("hours", b, left=True) - self._at_s(
            "hours", a, left=True
        )
        return float(hours / ((b - a) / _HOUR_S))

    def rate(
        self, meter: str, per: str = "hours", start=None, end=None
    ) -> float:
        """One meter per unit of another over a span, such as
        ``rate("starts", per="hours")``: starts per operating hour.

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Shifts
        >>> plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
        >>> usage = plan.forecast("2026-11-16", "2026-11-23")
        >>> usage.rate("starts", per="hours")
        0.0625
        """
        a = self._start_s if start is None else self._seconds(start, "start")
        b = self._end_s if end is None else self._seconds(end, "end")

        def change(m):
            return float(
                self._at_s(m, b, left=True) - self._at_s(m, a, left=True)
            )

        denominator = change(per)
        if denominator <= 0.0:
            raise ValueError(
                f"Meter {per!r} does not move from {self._moment(a)} to "
                f"{self._moment(b)}: no rate per it."
            )
        return change(meter) / denominator

    def life_at_usage(
        self,
        model,
        meter: str = "starts",
        per: str = "hours",
        start=None,
        end=None,
    ):
        """A life on two clocks taken at this plan's rate: ``model``'s
        ``at_usage`` at ``rate(meter, per=per)`` over the span (the
        forecast's by default), such as starts per operating hour.

        ``model`` is a life fitted on two clocks (surpyval's
        ``EquivalenceModel``, fitted to hours and starts); the life back
        is on the first clock (``per``), ready to be a block's or a
        ``NonRepairable``'s life.

        Raises
        ------
        TypeError
            If ``model`` has no ``at_usage`` (it is not a life on two
            clocks).

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Shifts
        >>> class TwoClocks:  # stands in for surpyval's EquivalenceModel
        ...     def at_usage(self, rate):
        ...         return f"the life at {rate} starts an hour"
        >>> plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
        >>> usage = plan.forecast("2026-11-16", "2026-11-23")
        >>> usage.life_at_usage(TwoClocks())
        'the life at 0.0625 starts an hour'
        """
        at_usage = getattr(model, "at_usage", None)
        if not callable(at_usage):
            raise TypeError(
                "life_at_usage takes a life fitted on two clocks (surpyval's "
                "EquivalenceModel, with at_usage); "
                f"got {model!r}."
            )
        return at_usage(self.rate(meter, per=per, start=start, end=end))

    def schedule(self, unit: str = "hours", use=None) -> DutySchedule:
        """The duty as steps over calendar time since the forecast's start,
        in ``unit``: the shape a duty that changes over time takes. With
        ``use``, a unit of use (``"km"``, ``"miles"``, ``"cycles"``, a
        meter of the plan's own) read as ``reading`` reads it, each step's
        rate of that use per ``unit`` of time: what a block whose life is
        counted in it takes as its ``"duty"``.

        Parameters
        ----------
        unit : str, optional
            The unit of the times (and of the time in a rate).
        use : str, optional
            The unit of use of a life counted in one; None (the default)
            for shares of the time.

        Examples
        --------
        >>> from repyability.schedule import DutyPlan, Rate
        >>> truck = DutyPlan(Rate(400, per="day", meter="km"))
        >>> plan = truck.forecast("2027-01-01", "2027-02-01")
        >>> steps = plan.schedule("hours", use="km")
        >>> steps.times, [round(x, 4) for x in steps.shares], steps.use
        ((0.0,), [16.6667], 'km')
        """
        scale = self._unit(unit)
        meter, per = ("hours", 1.0) if use is None else self.reading(use)
        if use is not None and meter == "hours":
            raise ValueError(
                f"use={use!r} is a unit of time: give the schedule with no "
                "use (shares of the time)."
            )
        knots, values = self._map(meter)
        row = values[0] / per
        times: List[float] = []
        shares: List[float] = []
        for k in range(len(knots) - 1):
            t0, t1 = knots[k], knots[k + 1]
            if t1 <= t0 or t1 <= self._start_s or t0 >= self._end_s:
                continue
            share = float((row[k + 1] - row[k]) / ((t1 - t0) / _HOUR_S))
            share = round(share * (1.0 if use is None else scale), 12)
            at = (max(t0, self._start_s) - self._start_s) / _HOUR_S / scale
            if shares and shares[-1] == share:
                continue
            times.append(float(at))
            shares.append(share)
        return DutySchedule(
            unit,
            tuple(times),
            tuple(shares),
            None if use is None else use_unit(use) or use,
        )

    # -- words and saving ----------------------------------------------------

    def describe(self) -> str:
        """Where the hours come from, stretch by stretch, in plain words:
        ``"exact runs to 16 Nov 03:30, then about 3 h a day"``."""
        start = self._origin + timedelta(seconds=self._start_s)
        end = self._origin + timedelta(seconds=self._end_s)
        phrases: List[Tuple[str, datetime]] = []
        for st in self._stretches:
            if st.end <= start or st.begin >= end:
                continue
            words = (
                "not running (no plan)"
                if st.part is None
                else st.part.describe()
            )
            if phrases and phrases[-1][0] == words:
                phrases[-1] = (words, st.end)
            else:
                phrases.append((words, st.end))
        year = self._clock.local(start).year
        text = []
        for i, (words, until) in enumerate(phrases):
            if i == len(phrases) - 1:
                text.append(words)
            else:
                local = self._clock.local(until)
                text.append(
                    f"{words} to {format_moment(local, local.year != year)}"
                )
        out = ", then ".join(text)
        if self.fill == "top_up" and any(
            isinstance(st.part, Rate) and st.layer == "background"
            for st in self._stretches
        ):
            out += (
                " (topped up to each period's amount where the specific "
                "parts end)"
            )
        return out

    def to_dict(self) -> dict:
        """The forecast as plain data: its span, readings, the readings at
        its start and end, its stretches, its notes and its plan."""
        start = self.at(self.start)
        end = self.at(self.end)
        return to_plain(
            {
                "start": self.start,
                "end": self.end,
                "read_at": self.read_at,
                "time_zone": self.time_zone,
                "fill": self.fill,
                "readings": self.readings,
                "meters": list(self.meters),
                "at_start": dict(start),
                "at_end": dict(end),
                "at_end_low": end.low,
                "at_end_high": end.high,
                "stretches": [s.to_dict() for s in self.stretches],
                "description": self.describe(),
                "notes": list(self.notes),
                "plan": self.plan.to_dict(),
            }
        )


def _build(plan: DutyPlan, start, end, readings, read_at) -> UsageForecast:
    """``plan.forecast``'s work (see ``DutyPlan.forecast``)."""
    clock_ = Clock(plan.time_zone)
    s = clock_.instant(start, "start")
    e = clock_.instant(end, "end")
    if not e > s:
        raise ValueError(f"end ({end}) must be after start ({start}).")
    r = s if read_at is None else clock_.instant(read_at, "read_at")
    origin, last = min(s, r), max(e, r)
    meters = plan.meters()
    given: Dict[str, float] = {}
    if readings is not None:
        if not isinstance(readings, dict):
            raise TypeError(
                "readings must be a dict of meter readings, such as "
                f"{{'hours': 12340}}; got {readings!r}."
            )
        for meter, value in readings.items():
            if meter not in meters:
                raise ValueError(
                    f"The plan has no meter {meter!r}; it has "
                    f"{', '.join(map(repr, meters))}."
                )
            given[meter] = nonnegative(
                value, f"The reading of meter {meter!r}"
            )
    got = pieces(plan, clock_, origin, last)
    span = (last - origin).total_seconds()
    read_s = (r - origin).total_seconds()
    start_s = (s - origin).total_seconds()
    notes = list(clock_.notes)
    maps = {}
    for meter in meters:
        knots, values = _knots(
            got.lines[meter], got.jumps[meter], origin, span
        )
        if meter in given:
            anchor = _value(knots, values[0], read_s)
            values = values + (given[meter] - anchor)
        else:
            anchor = _value(knots, values[0], start_s)
            values = values - anchor
            notes.append(
                f"Meter {meter!r} was not read: counted from 0 at the start."
            )
        maps[meter] = (knots, values)
    if any(st.part is None for st in got.stretches) and "hours" in meters:
        notes.append(
            "Some of the forecast has no part of the plan: nothing runs then."
        )
    runs = got.runs
    run_arrays = (
        np.array([(r[0] - origin).total_seconds() for r in runs]),
        np.array([(r[1] - origin).total_seconds() for r in runs]),
        [
            None if r[2] is None else (r[2] - origin).total_seconds()
            for r in runs
        ],
    )
    lost = None
    if plan.lost == "runs" and r > s and "hours" in given:
        raise ValueError(
            "Where whole runs are lost (lost='runs'), the runs go ahead or "
            "not from when the meters were read: give readings taken at or "
            f"before the forecast's start ({start}), not after ({read_at})."
        )
    if plan.lost == "runs" and "hours" in maps:
        sure_t, sure_v = _knots(got.sure_hours, [], origin, span)
        lost = _LostRuns(
            sure_t,
            sure_v[0],
            [
                (
                    (r[0] - origin).total_seconds(),
                    (r[1] - origin).total_seconds(),
                    r[3],
                    r[4],
                )
                for r in runs
                if r[4] is not None
            ],
            # From the hours' reading, or from the start where they were
            # not read (counted from 0 there).
            read_s if "hours" in given else start_s,
            span,
        )
        notes.append(
            "Whole runs are lost (lost='runs'): each run goes ahead with "
            "its chance, so when the hours reach a reading is its median, "
            "with the 5th and 95th percentiles as earliest and latest; the "
            "readings are expected values."
        )
    return UsageForecast(
        plan,
        clock_,
        s,
        e,
        origin,
        span,
        read_s,
        maps,
        run_arrays,
        got.stretches,
        given,
        notes,
        lost,
    )


def _register() -> None:
    from ._task import LIMIT_KINDS

    LIMIT_KINDS["usage"] = Usage


_register()
