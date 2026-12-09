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

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from repyability.rbd.results import _ResultMapping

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
    every : float
        The limit, in the meter's unit.
    last_done_reading : float
        The meter's reading when the task was last done.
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
    every: float
    last_done_reading: float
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
    "hours")`` (every 2,000 operating hours) or ``Usage(500, "starts")``.

    Examples
    --------
    >>> from repyability.schedule import Usage
    >>> Usage(2000, "hours").describe()
    'every 2,000 hours'
    """

    amount: float
    meter: str

    def __init__(self, amount, meter: str = "hours") -> None:
        if not isinstance(meter, str) or not meter:
            raise ValueError(f"meter must name a meter; got {meter!r}.")
        object.__setattr__(self, "amount", positive(amount, "Usage amount"))
        object.__setattr__(self, "meter", meter)

    def describe(self) -> str:
        return f"every {self.amount:,.6g} {self.meter}"

    def _task_limit(self, key: str, resets: Optional[bool]) -> "_UsageLimit":
        """This limit as a ``Task``'s ``every=`` or ``also=``: it counts
        again from the reading when the task is done unless ``resets`` is
        False (then it keeps to multiples from the last done reading)."""
        return _UsageLimit(self, key, True if resets is None else bool(resets))

    def to_dict(self) -> dict:
        return {"kind": "usage", "amount": self.amount, "meter": self.meter}

    @classmethod
    def from_dict(cls, data: dict) -> "Usage":
        if data.get("kind") != "usage":
            raise ValueError(f"Not a usage limit: kind {data.get('kind')!r}.")
        return cls(data["amount"], data["meter"])


@dataclass(frozen=True)
class _UsageLimit:
    """A ``Usage`` as a task's limit (the hook in ``_task.py``)."""

    usage: Usage
    key: str
    resets: bool

    def bind(self, task, start, end, context) -> "_BoundUsage":
        forecast = context.get("usage")
        if not isinstance(forecast, UsageForecast):
            raise ValueError(
                f"Task {task.name!r} falls due by use "
                f"({self.usage.describe()}): give usage=, the forecast of "
                "its meters (DutyPlan(...).forecast(...), or "
                "UsageForecast.calendar(...) for calendar time)."
            )
        if self.usage.meter not in forecast.meters:
            raise ValueError(
                f"Task {task.name!r} goes by meter {self.usage.meter!r}, "
                f"which the usage forecast does not have (it has "
                f"{', '.join(map(repr, forecast.meters))})."
            )
        reading = task.last_done_reading
        if reading is None and task.last_done is not None:
            reading = forecast.at(task.last_done)[self.usage.meter]
        if reading is None:
            raise ValueError(
                f"Task {task.name!r} falls due by use: give "
                "last_done_reading= (the meter reading when it was last "
                "done)."
            )
        return _BoundUsage(self, forecast, float(reading), start, task.name)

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


class _BoundUsage:
    """A limit by use in one ``Task.due`` call."""

    def __init__(self, limit, forecast, last_reading, start, name) -> None:
        self.limit, self.forecast = limit, forecast
        self.meter, self.amount = limit.usage.meter, limit.usage.amount
        self.last = last_reading
        self.start, self.name = start, name
        self.target = last_reading + self.amount
        # On fixed readings: the pending due's index (its reading the last
        # one on so many intervals) and moment.
        self.index, self.moment = 1, None

    def _due(self, target: float):
        from ._task import _Due

        f = self.forecast
        self.target = target
        c = f._crossing(self.meter, target, 0.0)
        if c.moment is None and not c.already_reached:
            self.moment = None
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
        self.moment = moment
        stop = c.next_stop_after
        return _Due(
            moment,
            self.limit.key,
            reading=target,
            stop_after=None if stop is None else stop.replace(tzinfo=None),
        )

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
        return self._due(self.last + self.amount)

    def after(self, done, due):
        f = self.forecast
        try:
            reading = f.at(done)[self.meter]
        except ValueError:
            return None  # done after the forecast ends
        lost = f._lost is not None and f._by_runs(self.meter)
        if lost and self.limit.resets:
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
        if self.limit.resets:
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
        if self.moment is not None and self.moment <= done:
            # Its own due reached by when the task was done (whichever
            # limit set the date) was met: on from its index, which the
            # meter read back there may not reach (its moment rounded to
            # the microsecond, or a reading a few last bits long).
            k = max(k, self.index + 1)
        self.index = max(k, 1)
        nxt = self._due(self.last + self.index * self.amount)
        # Where whole runs are lost, on fixed readings, a due reached by
        # when the task was done (by when()'s own rule, its median at or
        # before then: an overdue task done at the start, or late at a
        # visit, met more than the expected reading) was met by it: on
        # to the first not reached.
        while lost and nxt is not None and _by(f, nxt.moment, done):
            self.index += 1
            nxt = self._due(self.last + self.index * self.amount)
        return nxt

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
        totals = lost.totals_at(when)

        def reached(total: float) -> bool:
            # (To the microsecond a moment is known to: a total reached at
            # ``done`` itself, a run going on then, is found there again
            # only to the rounding of the time's arithmetic.)
            (median,) = lost.percentiles(float(total), [0.5])
            return median is not None and median <= when + 1e-6

        low, high = 0, totals.size  # totals[:low] reached, [high:] not
        while low < high:
            middle = (low + high) // 2
            if reached(totals[middle]):
                low = middle + 1
            else:
                high = middle
        return base + float(totals[max(low - 1, 0)])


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
    rate = np.cumsum(dr, axis=1)[:, :-1]
    inc = rate * np.diff(u) / _HOUR_S
    before = np.concatenate(
        [np.zeros((3, 1)), np.cumsum(inc + ja[:, :-1], axis=1)], axis=1
    )
    after = before + ja
    values = np.empty((3, 2 * len(u)))
    values[:, 0::2] = before
    values[:, 1::2] = after
    return np.repeat(u, 2), values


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
    frac = np.where(width > 0, (t - t0) / np.where(width > 0, width, 1.0), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    out = v0 + (v1 - v0) * frac
    return out


def _cross(t_knots, row, v: float) -> Optional[float]:
    """The first time (seconds) the running total reaches ``v``; None if
    it never does; -inf if it had at the first knot."""
    t = float(crossings(t_knots, row, np.array([v]))[0])
    return None if np.isnan(t) else t


def crossings(
    t_knots, row, values: np.ndarray, passed: bool = False
) -> np.ndarray:
    """The first times (seconds) the running total reaches each of
    ``values``: NaN where it never does, -inf where it had at the first
    knot. With ``passed``, the first times it is past each: where it
    stood at one, when it next moves on (a cost at an operating time the
    meter stops at falls when it runs again, as an expected cost accrues
    with the running total)."""
    values = np.asarray(values, dtype=float)
    k = np.searchsorted(row, values, side="right" if passed else "left")
    out = np.full(values.shape, np.nan)
    out[k == 0] = -np.inf
    inside = (k > 0) & (k < len(row))
    k = k[inside]
    t0, t1, v0, v1 = t_knots[k - 1], t_knots[k], row[k - 1], row[k]
    flat = t1 == t0
    width = np.where(flat, 1.0, v1 - v0)
    out[inside] = np.where(
        flat, t1, t0 + (values[inside] - v0) * (t1 - t0) / width
    )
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
    only read costs nothing more): each interval between two knots (a
    run's start or end, a bend of the sure hours) keeps the distribution
    of the runs over by then (shared by the intervals until the next run
    is over), the run going on in it and the hours either side, and
    every reading is answered from those, its interval found by halving
    (the chance a reading is reached by a moment only grows)."""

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
        totals = np.zeros(1, dtype=np.int64)  # microseconds of running
        chances = np.ones(1)
        hours = totals / (_US * _HOUR_S)
        steps: List[tuple] = []
        g = 0
        for k0, k1 in zip(knots, knots[1:]):
            while g < len(order) and order[g][1][-1][1] <= k0:
                chance, spans = order[g]
                length = sum(round((b - a) * _US) for a, b in spans)
                totals, chances = _merged(
                    np.concatenate([totals, totals + length]),
                    np.concatenate([chances * (1 - chance), chances * chance]),
                )
                hours = totals / (_US * _HOUR_S)
                g += 1
            running, done = 0.0, (0.0, 0.0)
            if g < len(order) and order[g][1][0][0] <= k0:
                running, spans = order[g]
                done = tuple(
                    sum(max(0.0, min(b, t) - a) for a, b in spans) / _HOUR_S
                    for t in (k0, k1)
                )
            sure = (self._sure(k0) - base, self._sure(k1) - base)
            steps.append((k0, k1, hours, chances, running, done, sure))
        return steps

    def _sure(self, t: float) -> float:
        return float(_value(self.sure_t, self.sure_v, t))

    @staticmethod
    def _reached(step, need: float, at_end: bool):
        """The moments in ``step`` each outcome reaches ``need`` (inf: not
        in it), with their chances; or, ``at_end``, the chance it is
        reached by the step's end."""
        k0, k1, hours, chances, running, done, sure = step
        tolerance = 1e-9 * max(1.0, abs(need))
        moments, weights = [], []
        for weight, extra in ((running, done), (1.0 - running, (0.0, 0.0))):
            if weight == 0.0:
                continue
            f0, f1 = extra[0] + sure[0], extra[1] + sure[1]
            gap = need - hours
            if at_end:
                weights.append(chances[gap - tolerance <= f1].sum() * weight)
                continue
            reach = np.full(hours.size, np.inf)
            reached = gap - tolerance <= f0
            reach[reached] = k0
            rising = ~reached & (gap - tolerance <= f1)
            if f1 > f0:
                reach[rising] = np.clip(
                    k0 + (gap[rising] - f0) * (k1 - k0) / (f1 - f0), k0, k1
                )
            moments.append(reach)
            weights.append(chances * weight)
        if at_end:
            return float(sum(weights))
        return np.concatenate(moments), np.concatenate(weights)

    def totals_at(self, t: float) -> np.ndarray:
        """The hours that may have run from the origin by ``t`` (seconds),
        one for each outcome with a chance: the readings a task done then
        may have met, for ``_crossing``'s rule to choose among."""
        steps = self.steps
        starts = [step[0] for step in steps]
        i = int(np.searchsorted(starts, t, side="right")) - 1
        k0, k1, hours, chances, running, done, sure = steps[max(i, 0)]
        x = 0.0 if k1 <= k0 else min(max((t - k0) / (k1 - k0), 0.0), 1.0)
        at_sure = sure[0] + x * (sure[1] - sure[0])
        at_done = done[0] + x * (done[1] - done[0])
        kept = chances > 0.0
        out = [] if running >= 1.0 else [hours[kept] + at_sure]
        if running > 0.0:
            out.append(hours[kept] + at_sure + at_done)
        return np.unique(np.concatenate(out))

    def percentiles(self, need: float, qs) -> List[Optional[float]]:
        """The first moments (seconds) by which the hours run from the
        origin reach ``need`` with each chance in ``qs``; None past the
        end."""
        out: List[Optional[float]] = []
        for q in qs:
            lo, hi = 0, len(self.steps)
            while lo < hi:  # the first step by whose end the chance is q
                mid = (lo + hi) // 2
                if self._reached(self.steps[mid], need, True) >= q:
                    hi = mid
                else:
                    lo = mid + 1
            if lo == len(self.steps):
                out.append(None)
                continue
            moments, weights = self._reached(self.steps[lo], need, False)
            keep = np.isfinite(moments)
            moments, weights = moments[keep], weights[keep]
            order = np.argsort(moments, kind="stable")
            cum = np.cumsum(weights[order])
            i = min(int(np.searchsorted(cum, q)), cum.size - 1)
            out.append(float(moments[order][i]))
        return out


def _merged(totals: np.ndarray, chances: np.ndarray):
    """Equal totals' chances added."""
    totals, index = np.unique(totals, return_inverse=True)
    if totals.size > _MOST_TOTALS:
        raise NotImplementedError(
            "The runs gone ahead could add up to more than "
            f"{_MOST_TOTALS:,} different totals (runs of many different "
            "lengths): too many to work out when the hours reach a reading "
            "with whole runs lost. Count the running as an expected value "
            "(lost='hours')."
        )
    return totals, np.bincount(index, weights=chances)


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
        already = start_value >= reading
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
        self, every: Usage, last_done_reading: float, start=None, end=None
    ) -> UsageDue:
        """When a limit by use falls due from ``start`` to ``end`` (the
        forecast's by default): at the readings ``last_done_reading +
        every``, ``+ 2 * every``, ... (each due counted from the one before,
        as when every task is done when it falls due).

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
        last = nonnegative(last_done_reading, "last_done_reading")
        a = self._start_s if start is None else self._seconds(start, "start")
        b = self._end_s if end is None else self._seconds(end, "end")
        knots, values = self._map(every.meter)
        top = float(values[0][-1])
        crossings: List[Crossing] = []
        target = last + every.amount
        overdue = False
        # Where whole runs are lost, a reading's median can be past the
        # expected readings' last: search until one is not reached.
        while target <= top + 1e-9 or not crossings or self._lost is not None:
            c = self._crossing(every.meter, target, a)
            if c.already_reached:
                if not crossings and not overdue:
                    overdue = True
                    crossings.append(c)
                target += every.amount
                continue
            if c.moment is None:
                break
            t = (
                self._clock.instant(c.moment, "m") - self._origin
            ).total_seconds()
            if t > b + 1e-6:
                break
            crossings.append(c)
            target += every.amount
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
        span's periods add up to the readings' change over it.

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
        """Operating time (or use) since the forecast's start at each
        moment, in ``unit`` (the unit a model's life was fitted in): how a
        model in operating time is reached from dates. A unit of use
        (``"km"``, ``"cycles"``) is read from the plan's meter of it (see
        ``reading``). A moment or a sequence (an array back).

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
        values = (
            self._at_s(meter, t) - self._at_s(meter, self._start_s)
        ) / scale
        return float(values[0]) if single else values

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
        base = float(_value(knots, values[0], self._start_s))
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

        ``model`` is a life fitted on two clocks (surpyval 0.28's
        ``EquivalenceModel``, fitted to hours and starts); the life back
        is on the first clock (``per``), ready to be a block's or a
        ``NonRepairable``'s life.

        Raises
        ------
        TypeError
            If ``model`` has no ``at_usage`` (a life on two clocks needs
            surpyval 0.28 or later).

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
                "EquivalenceModel, surpyval 0.28 or later, with at_usage); "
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
