"""The days tasks fall on, found by looking at each day of some years on
its own, with nothing of RePyability's: rules of every kind, as the guide
to schedules says them, and when tasks with one or more are due and done.

A day is a whole number, counted from the first of the years looked at.
"""

from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from repyability.schedule import Recurrence

WEEK = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
WEEKEND = (5, 6)
#: The longest run of days a rule here leaves out, and more.
APART = 40


class Days:
    """The days of ``years`` years from the first of January ``since``,
    read off the calendar."""

    def __init__(self, since: int, years: int):
        self.first = date(since, 1, 1)
        self.size = (date(since + years, 1, 1) - self.first).days
        self.number = np.arange(self.size)
        at = np.datetime64(self.first) + self.number
        months = at.astype("datetime64[M]")
        #: The day of its month, and how many that has.
        self.day = (at - months).astype(int) + 1
        after = (months + 1).astype("datetime64[D]")
        self.long = (after - months.astype("datetime64[D]")).astype(int)
        #: Its month, of its year and counted on from any one.
        self.count = months.astype(int)
        self.month = self.count % 12 + 1
        #: Its day of the week from Monday, 0, and its week.
        self.weekday = (self.number + self.first.weekday()) % 7
        self.week = (self.number + self.first.weekday()) // 7

    def date(self, day: int) -> str:
        return str(self.first + timedelta(days=int(day)))

    def of(self, day: Optional[date]) -> int:
        return -1 if day is None else (day - self.first).days


class Rule:
    """A rule as a user makes it (``given``), and the days it falls on:
    those that ``named(anchor, days)`` says it names, for some ``days`` and
    the ``anchor`` it counts from, up to its ``last``, in the months of its
    ``season``; one that is not ``kept`` is left out, or ``moved``."""

    def __init__(self, given: Recurrence, days: Days, named: Callable):
        self.given, self.days, self.named = given, days, named
        self.anchor: Optional[int] = None
        self.last = days.size
        self.season: Optional[List[int]] = None
        self.kept = np.ones(days.size, bool)
        self.moved = "skip"
        self.interval = False

    def falls(self, anchor: Optional[int], low: int, high: int):
        """The days from ``low`` to ``high`` it falls on."""
        # (One moved into them may be named a little before or after.)
        first = max(low - APART, anchor or 0, 0)
        days = np.arange(
            first, min(high + APART, self.last + 1, self.days.size)
        )
        found = days[self.named(anchor, days)]
        if self.season is not None:
            found = found[np.isin(self.days.month[found], self.season)]
        if self.moved == "skip":
            found = found[self.kept[found]]
        else:
            step = -1 if self.moved == "before" else 1
            for _ in range(APART):
                inside = (found >= 0) & (found < self.days.size)
                found = found[inside]
                found = found + step * ~self.kept[found]
            found = np.unique(found)
        return found[(found >= low) & (found < high)]

    def after(self, anchor: Optional[int], day: int) -> Optional[int]:
        """The first day after ``day`` it falls on."""
        low, long = day + 1, 400
        while low < self.days.size:
            found = self.falls(anchor, low, low + long)
            if found.size:
                return int(found[0])
            low, long = low + long, 2 * long
        return None


def _of_month(rng, days: Days, worked: np.ndarray):
    """A day of the month, as given, and which days are one: a date, the
    nth of a day of the week, or of the days ``worked``."""
    kind = str(rng.choice(["day", "late day", "weekday", "workday"]))
    if kind in ("day", "late day"):
        late = kind == "late day"
        day = int(rng.integers(29, 32) if late else rng.integers(1, 29))
        if late and rng.random() < 0.5:
            return {"day": day, "short_months": "skip"}, days.day == day
        return {"day": day}, days.day == np.minimum(day, days.long)
    if kind == "weekday":
        nth = int(rng.choice([1, 2, 3, 4, 5, -1, -2, -5]))
        week = int(rng.integers(7))
        place = (days.day - 1) // 7 + 1
        if nth < 0:
            place = -((days.long - days.day) // 7 + 1)
        on = (days.weekday == week) & (place == nth)
        return {"weekday": WEEK[week], "nth": nth}, on
    nth = int(rng.choice([1, 2, 5, 10, -1, -2]))
    # Its place among those of its month, from the first or from the last.
    before = np.r_[0, np.cumsum(worked)]
    start = days.number - days.day + 1
    place = before[1:] - before[start]
    if nth < 0:
        end = np.minimum(start + days.long, days.size)
        place = before[1:] - before[end] - 1
    return {"workday": nth}, worked & (place == nth)


def a_rule(rng, days: Days, interval=None, ends=True, least=5) -> Rule:
    """A rule of any kind with any of its options: an ``interval`` (of at
    ``least`` so many days) or a pattern of dates; one that ``ends``, or
    goes on."""
    while True:
        try:
            return _drawn(rng, days, interval, ends, least)
        except ValueError:
            pass  # (a 31st of June, or a rule that falls on no day)


def _drawn(rng, days: Days, interval, ends: bool, least: int) -> Rule:
    if interval is None:
        interval = bool(rng.random() < 0.4)
    kinds = ["days", "weeks", "months", "years", "working days"]
    if not interval:
        kinds = ["weekly", "monthly", "monthly", "yearly", "on"]
    kind = str(rng.choice(kinds if ends or interval else kinds[:-1]))
    more: Dict[str, Any] = {}
    rule = Rule(None, days, None)  # type: ignore[arg-type]
    rule.interval = interval
    out: List[Any] = []
    if rng.random() < 0.4:
        for _ in range(int(rng.integers(1, 6))):
            first = int(rng.integers(3000))
            last = first + int(rng.choice([0, 0, rng.integers(20)]))
            rule.kept[first : last + 1] = False
            pair = days.date(first), days.date(last)
            out.append(pair[0] if first == last else pair)
    weekdays = ~np.isin(days.weekday, WEEKEND)
    if rng.random() < 0.3:
        rule.kept &= weekdays
        out.append("Sat-Sun")
    # (Working days are Monday to Friday where no day of the week is said.)
    worked = rule.kept & weekdays
    on = np.zeros(days.size, bool)
    if kind in ("monthly", "yearly"):
        which, on = _of_month(rng, days, worked)
        more.update(which)
    if kind == "working days" or "workday" in more:
        rule.kept = worked
    elif out and rng.random() < 0.5:
        rule.moved = more["moved"] = str(rng.choice(["before", "after"]))
    if out:
        more["excluding"] = out
    if rng.random() < 0.2 and kind not in ("yearly", "years"):
        first, many = int(rng.integers(12)), int(rng.integers(4, 11))
        rule.season = [(first + j) % 12 + 1 for j in range(many)]
        more["season"] = {"months": rule.season}
    if ends and kind != "on" and rng.random() < 0.15:
        rule.last = int(rng.integers(900, 2500))
        more["until"] = days.date(rule.last)
    if interval or (kind != "on" and rng.random() < 0.5):
        rule.anchor = int(rng.integers(60, 500))
    if interval:
        _an_interval(rng, rule, kind, more, least)
    else:
        _a_pattern(rng, rule, kind, more, on)
    return rule


def _an_interval(rng, rule: Rule, kind: str, more: dict, least: int) -> None:
    """Every so many days, weeks, months, years or working days."""
    days, anchor = rule.days, rule.anchor
    assert anchor is not None
    longest = {"days": 200, "weeks": 30, "months": 15, "years": 2}
    low = {"days": least, "weeks": least // 7 + 1, "working days": least}
    n = int(rng.integers(low.get(kind, 1), longest.get(kind, 60 + least)))
    named: Callable
    if kind in ("months", "years"):
        step = n * (12 if kind == "years" else 1)
        skip = rng.random() < 0.3
        if skip:
            more["short_months"] = "skip"

        def named(at, k):
            day = days.day[at]
            falls = days.day[k] == (
                day if skip else np.minimum(day, days.long[k])
            )
            return falls & ((days.count[k] - days.count[at]) % step == 0)

    elif kind == "working days":
        place = np.cumsum(rule.kept)

        def named(at, k):
            # (From a day not worked, the first is the nth after it.)
            on = (place[k] - place[at]) % n == 0
            return rule.kept[k] & on

    else:
        step = n * (7 if kind == "weeks" else 1)

        def named(at, k):
            return (k - at) % step == 0

    rule.named = named
    rule.given = Recurrence.every(n, kind, days.date(anchor), **more)


def _a_pattern(rng, rule: Rule, kind: str, more: dict, on) -> None:
    """Days of the week, of the month or of the year, or given dates."""
    days = rule.days
    if kind == "on":
        dates = np.sort(rng.choice(3000, 25, replace=False))
        on[dates] = True
        rule.named = lambda at, k: on[k]
        rule.given = Recurrence.on([days.date(d) for d in dates], **more)
        return
    every, counted = 1, days.count
    if rule.anchor is not None:
        more["anchor"] = days.date(rule.anchor)
        every = int(rng.integers(1, 3 if kind == "yearly" else 5))
    step = every
    if kind == "weekly":
        week = np.sort(rng.choice(7, int(rng.integers(1, 4)), replace=False))
        on, counted = np.isin(days.weekday, week), days.week
        words = ", ".join(WEEK[day] for day in week)
        rule.given = Recurrence.weekly(words, every=every, **more)
    elif kind == "monthly":
        rule.given = Recurrence.monthly(every=every, **more)
    else:
        month = int(rng.integers(1, 13))
        on, counted = on & (days.month == month), days.count // 12
        rule.given = Recurrence.yearly(month=month, every=every, **more)

    def named(at, k):
        if at is None:
            return on[k]
        return on[k] & ((counted[k] - counted[at]) % step == 0)

    rule.named = named


def walked(
    rules: List[Rule],
    resets: Optional[bool],
    visits: Optional[Rule],
    start: int,
    end: int,
    last: Optional[int],
) -> List[Tuple[int, int, int]]:
    """Each time a task is done from ``start`` to ``end``, both included:
    the day it is due, the day it is done, and the rule that set it. It is
    due on the first day any of the rules falls on after it was ``last``
    done; one due before the start is done on it, any other then, or on the
    first day of ``visits`` from then on. An interval then counts from the
    day it was done (as every rule does if it ``resets``, and none if not),
    but for one that set the day and was done on it."""
    counts = [
        rule.interval if resets is None else resets and rule.anchor is not None
        for rule in rules
    ]
    anchors = [
        last if again and last is not None else rule.anchor
        for rule, again in zip(rules, counts)
    ]
    at = start - 1 if last is None else last
    nexts = [rule.after(a, at) for rule, a in zip(rules, anchors)]
    found: List[Tuple[int, int, int]] = []
    while True:
        due, which = min(
            ((day, i) for i, day in enumerate(nexts) if day is not None),
            default=(end + 1, 0),
        )
        done: Optional[int] = max(due, start)
        if due >= start and visits is not None and due <= end:
            done = visits.after(visits.anchor, due - 1)
        if due > end or done is None or done > end:
            return found
        found.append((due, done, which))
        for i, rule in enumerate(rules):
            if counts[i] and not (i == which and done == due):
                anchors[i] = done
                nexts[i] = rule.after(done, done)
            elif nexts[i] is not None and nexts[i] <= done:
                nexts[i] = rule.after(anchors[i], done)
