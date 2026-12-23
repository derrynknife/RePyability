"""Random tasks on random duty plans against the duty walked a minute at a
time, by the guide's words and not the code's: which minutes the equipment
runs, what its meters read, and when each task falls due and is done
(UC-31, UC-32, UC-100, UC-102, UC-103 and UC-107 to UC-110 of
``repyability/schedule/README.md``)."""

import math
import random
from datetime import datetime, timedelta

import numpy as np
import pytest

from repyability.schedule import (
    Continuous,
    DutyPlan,
    Rate,
    Recurrence,
    Roster,
    Runs,
    Shifts,
    Task,
    Usage,
)

START, DAYS = datetime(2027, 1, 1), 150
DAY = 1_440  # minutes, as every time below is
END = DAYS * DAY
# The minutes walked: the one that starts as the forecast ends, too.
WALKED = END + 1
WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
READINGS = {"hours": 12_000.0, "starts": 900.0}


def moment(minute):
    return START + timedelta(minutes=minute)


def month(day):
    return moment(day * DAY).month


def date(day):
    return str(moment(day * DAY).date())


def clock(minute):
    return f"{minute // 60 % 24:02d}:{minute % 60:02d}"


# --------------------------------------------------------------- the duty


def worked(day):
    return moment(day * DAY).weekday() < 5


def working_days_on(day, n):
    """The ``n``-th working day after ``day``."""
    while n:
        day += 1
        n -= worked(day)
    return day


def ending(rng, first):
    """The last day a rule may fall on, ``first`` or later, if it has one,
    and that as the rule's option."""
    if rng.random() < 0.7:
        return END, {}
    last = rng.randint(first, DAYS)
    return last, {"until": date(last)}


def on_days(rng):
    """Some days, as days of the week or as a rule, and which days those
    are, read off the calendar."""
    last, ends = ending(rng, 20)
    given, falls = days_of(rng, ends)
    if isinstance(given, str):
        return given, falls
    return given, lambda day: day <= last and falls(day)


def days_of(rng, ends):
    """The days ``on_days`` gives, where a rule's end is not looked at."""
    kinds = ["week", "every", "worked", "nth", "last", "day", "weekday"]
    kind = rng.choice(kinds)
    if kind == "week":
        days = sorted(rng.sample(range(7), rng.randint(1, 6)))
        named = ", ".join(WEEK[d] for d in days)
        return named, lambda day: moment(day * DAY).weekday() in days
    if kind == "every":
        # (Every 3 days for 3 days would be all the time.)
        n, k = rng.randint(4, 30), rng.randint(-20, 20)
        rule = Recurrence.every(n, "days", date(k), **ends)
        return rule, lambda day: day >= k and (day - k) % n == 0
    if kind == "worked":
        n, k = rng.randint(4, 20), working_days_on(rng.randint(-20, 16), 1)
        rule = Recurrence.every(n, "working days", date(k), **ends)
        days = set()
        while k <= DAYS:
            days.add(k)
            k = working_days_on(k, n)
        return rule, lambda day: day in days
    w, n = rng.randrange(7), rng.randint(1, 4)
    if kind == "nth":
        rule = Recurrence.monthly(weekday=WEEK[w], nth=n, **ends)
        return rule, lambda day: (
            moment(day * DAY).weekday() == w
            and (moment(day * DAY).day + 6) // 7 == n
        )
    if kind == "last":
        rule = Recurrence.monthly(weekday=WEEK[w], nth=-1, **ends)
        return rule, lambda day: (
            moment(day * DAY).weekday() == w and month(day) != month(day + 7)
        )
    n = rng.randint(1, 28)
    if kind == "day":
        rule = Recurrence.monthly(day=n, **ends)
        return rule, lambda day: moment(day * DAY).day == n
    rule = Recurrence.monthly(day=n, excluding=["Sat-Sun"], **ends)
    return rule, lambda day: (
        moment(day * DAY).day == n and moment(day * DAY).weekday() < 5
    )


def window(rng):
    """Clock times on some days, as given to ``Shifts`` and to
    ``outages=``, and the minutes from start to stop of each."""
    days, falls = on_days(rng)
    first = 15 * rng.randrange(96)
    length = DAY if rng.random() < 0.3 else 15 * rng.randrange(4, 80)
    stop = clock(first + length)
    if rng.random() < 0.3:
        length = 15 * rng.randrange(4, 480) if length < DAY else 3 * DAY
        stop = length / 60
    each = [
        (day * DAY + first, day * DAY + first + length)
        for day in range(-9, DAYS + 1)
        if falls(day)
    ]
    return (days, clock(first), stop), each


def as_runs(each, season):
    """What starts in the season, in order; whole days go on into what
    starts as they end, as one run."""
    runs, whole = [], False
    for a, b in sorted(each):
        if month(a // DAY) not in season:
            continue
        on = runs.pop()[0] if whole and runs[-1][1] == a else a
        runs.append((on, b))
        whole = (b - a) % DAY == 0
    return runs


def clash(runs):
    """Whether two runs of a part share a minute of the forecast's, or of
    the days before it that reach into it."""
    return any(b > c for (_, b), (c, _) in zip(runs, runs[1:]))


def days_on(rng, season):
    """Shifts or a roster, as (class, arguments), and its runs: each from
    the day it starts in the season; a stop at the start's time is 24 hours
    on."""
    if rng.random() < 0.6:
        while True:
            many = [window(rng) for _ in range(rng.choice([1, 1, 2, 3]))]
            runs = as_runs([r for _, each in many for r in each], season)
            if not clash(runs):
                break
        return (Shifts, ([given for given, _ in many],)), runs
    first = 15 * rng.randrange(96)
    length = DAY if rng.random() < 0.3 else 15 * rng.randrange(4, 80)
    turns = tuple(rng.randint(1, 6) for _ in range(rng.choice([2, 2, 4])))
    back = rng.randint(0, 40)
    made = Roster, (turns, date(-back), clock(first), clock(first + length))
    cycle = [k % 2 == 0 for k, n in enumerate(turns) for _ in range(n)]
    each = [
        (day * DAY + first, day * DAY + first + length)
        for day in range(-9, DAYS + 1)
        if cycle[(day + back) % len(cycle)]
    ]
    return made, as_runs(each, season)


class Duty:
    """A random plan, with the hours run and the starts in each minute."""

    def __init__(self, rng):
        self.hours, self.starts = np.zeros(WALKED), np.zeros(WALKED)
        self.weight = rng.choice([1.0, 1.0, 0.8, 0.5])
        season = range(1, 13)
        if rng.random() < 0.25:
            season = sorted(rng.sample(range(1, 7), rng.randint(2, 5)))
        self.off = np.zeros(WALKED, bool)
        outages, a = [], 0
        for _ in range(rng.choice([0, 0, 1, 2])):
            a += rng.randint(1, 50 * DAY)
            b = a + rng.randint(30, 12 * DAY)
            outages.append((moment(a), moment(b)))
            self.off[a:b] = True
            a = b + 1
        for _ in range(rng.choice([0, 0, 1, 2])):
            given, each = window(rng)
            if rng.random() < 0.3 and isinstance(given[0], Recurrence):
                # A rule alone: the whole of its days.
                given = given[0]
                each = [
                    (a // DAY * DAY, a // DAY * DAY + DAY) for a, _ in each
                ]
            outages.append(given)
            for a, b in each:
                self.off[max(a, 0) : max(b, 0)] = True
        # Exact runs, from the first one's start to the last one's stop.
        left, exact = np.ones(WALKED, bool), []
        if rng.random() < 0.4:
            a = rng.randint(0, 60 * DAY)
            for _ in range(rng.randint(1, 6)):
                a += rng.randint(1, 3 * DAY)
                exact.append((a, a + rng.randint(5, 2 * DAY)))
                a = exact[-1][1]
            left[exact[0][0] : a] = False
            self.lay([r for r in exact if month(r[0] // DAY) in season])
        # One part, or one until a day and another from it.
        cut = rng.randint(20, DAYS - 20) if rng.random() < 0.35 else WALKED
        parts = []
        for first, last in ((0, cut), (cut, WALKED))[: 1 + (cut < WALKED)]:
            mine = left.copy()
            mine[: first * DAY] = mine[last * DAY :] = False
            made, args = self.part(rng, mine, season)
            parts.append(
                made(*args, **({"from_": date(cut)} if first else {}))
            )
        runs = [(moment(a), moment(b)) for a, b in exact]
        self.plan = DutyPlan(
            background=parts,
            specific=[Runs(runs)] if exact else [],
            outages=outages,
            season=season if len(season) < 12 else None,
            utilisation=self.weight,
        )
        # The meters are read at midnight, or partway through the first day.
        self.read = rng.choice([0, 0, rng.randrange(DAY)])
        self.forecast = self.plan.forecast(
            moment(self.read),
            moment(END),
            readings={m: READINGS[m] for m in self.plan.meters()},
        )
        self.hours[: self.read] = self.hours[END:] = 0.0
        # (A start just as they are read is in the reading.)
        self.first = self.starts[self.read]
        self.starts[: self.read + 1] = 0.0

    def part(self, rng, mine, season):
        """A part over the minutes that are ``mine``."""
        kind = rng.choice(["days", "days", "days", "days", "rate", "all"])
        if kind == "days":
            made, runs = days_on(rng, season)
            self.lay(runs, mine)
            return made
        days = range(DAYS + 1)
        in_season = np.repeat([month(d) in season for d in days], DAY)[:WALKED]
        if kind == "all":
            # A run of its own only where it comes back from an outage.
            edges = np.flatnonzero(np.diff(np.r_[0, in_season, 0]))
            self.lay(edges.reshape(-1, 2), mine, starts=False)
            return Continuous, ()
        per = rng.choice(["day", "week", "month"])
        amount = rng.randint(1, {"day": 24, "week": 168, "month": 672}[per])
        length = {"day": [1] * 6, "week": [7] * 6}.get(
            per, [31, 28, 31, 30, 31, 30]
        )
        each = np.repeat([length[month(d) - 1] for d in days], DAY)[:WALKED]
        on = mine & in_season & ~self.off
        self.hours[on] = self.weight * amount / (each[on] * DAY)
        return Rate, (amount, per)

    def lay(self, runs, mine=None, starts=True):
        """Lay runs on the minutes that are ``mine`` and in no outage. A
        run's start counts, and so does its coming back from an outage."""
        for a, b in runs:
            minutes = slice(max(a, 0), max(min(b, WALKED), 0))
            on = ~self.off[minutes]
            if mine is not None:
                on &= mine[minutes]
            self.hours[minutes][on] = self.weight / 60
            for k in np.flatnonzero(on & ~np.r_[False, on[:-1]]):
                minute = minutes.start + k
                if (starts and minute == a) or (
                    minute > 0 and self.off[minute - 1]
                ):
                    self.starts[minute] += self.weight


class Meter:
    """What a meter reads at any time, and when it gets to a reading."""

    def __init__(self, base, added, jumps):
        self.added, self.jumps = added, jumps
        # At the start of each minute (starts: before the one in it).
        self.reading = base + np.r_[0.0, np.cumsum(added)]

    def at(self, t):
        if self.jumps:
            return self.reading[int(t) + 1]
        return np.interp(t, np.arange(self.reading.size), self.reading)

    def reaches(self, x):
        k = int(np.searchsorted(self.reading, x - 1e-7))
        if k == self.reading.size:
            return None
        if k == 0:
            return -1  # before the first day: overdue
        if self.jumps:
            return k - 1
        a, b = self.reading[k - 1 : k + 1]
        # (At the whole minute that only the sum's rounding tells it from: a
        # run that stops at midnight does not stop the day before.)
        t = k - 1 + (x - a) / (b - a)
        return round(t) if abs(t - round(t)) < 1e-6 else t

    def as_a_run_stops(self, rng):
        """What it adds up to by a minute at which a run stops, if one
        does."""
        on = self.added > 0
        stops = np.flatnonzero(on[:-1] & ~on[1:]) + 1
        if not stops.size:
            return None
        return math.fsum(self.added[: rng.choice(stops.tolist())])


# ----------------------------------------------------- limits, by the guide


class ByUse:
    """Due at a reading, then every so much of the meter: on from what it
    reads when the task is done, or keeping to its own readings."""

    def __init__(self, meter, every, due, resets):
        self.meter, self.every, self.resets = meter, every, resets
        self.due = due

    def next(self):
        return self.meter.reaches(self.due)

    def done(self, t):
        now = self.meter.at(t)
        if self.resets:
            self.due = now
        while self.due <= now + 1e-7:
            self.due += self.every


class AtReadings:
    """Due once at each of a few readings, or on its own day where the meter
    is not there by then."""

    def __init__(self, meter, jobs):
        self.meter, self.jobs = meter, jobs

    def next(self):
        if not self.jobs:
            return None
        reading, day = self.jobs[0]
        times = [self.meter.reaches(reading), day * DAY]
        return min(t for t in times if t is not None)

    def done(self, t):
        now = self.meter.at(t)
        while self.jobs:
            reading, day = self.jobs[0]
            if reading > now + 1e-7 and day > t // DAY:
                return
            self.jobs.pop(0)


class ByDays:
    """Due on a day, then every so many days until a last one: on from the
    day the task is done, or keeping to its own days."""

    def __init__(self, every, day, last, resets):
        self.every, self.day, self.resets = every, day, resets
        self.last = last

    def next(self):
        return self.day * DAY if self.day <= self.last else None

    def after(self, day):
        return day + self.every

    def done(self, t):
        day = int(t // DAY)
        if self.resets:
            self.day = day
        while self.day <= day:
            self.day = self.after(self.day)


class ByWorkingDays(ByDays):
    """The same, in working days, first due on one."""

    def after(self, day):
        return working_days_on(day, self.every)


def walk(limits, visits):
    """Each time the task falls due: the day, the day it is done, the limit
    that set it and when. The first limit reached does (at one moment, the
    first given). It is done then, or at the start of the day of the first
    visit after that day; with no visit left it is not done. One due before
    the first day is done at its start."""
    out = []
    while True:
        reached = [(limit.next(), k) for k, limit in enumerate(limits)]
        reached = [r for r in reached if r[0] is not None and r[0] < END]
        if not reached:
            return out
        t, k = min(reached)
        day = on = int(t // DAY)
        if day < 0:
            on = 0
        elif visits is not None:
            on = next((v for v in visits if v >= day), DAYS)
        if on >= DAYS:
            return out
        out.append((day, on, k, t))
        for limit in limits:
            limit.done(t if on == day else on * DAY)


def task(rng, meters, at_stops):
    """A random task of one to four limits, and its limits for ``walk``;
    ``at_stops``, one by the hours first falls due just as a run stops."""
    resets = rng.choice([None, True, False])
    counts_on = resets is not False
    given, limits = [], []
    # Last done at a reading of each meter, some overdue since, or never
    # (each limit by use then has a first reading of its own).
    never = rng.random() < 0.35
    late = rng.choice([1, 1, 8, 8])
    since = {
        "hours": round(rng.uniform(0, 90 * late), 2),
        "starts": rng.randint(0, 6 * late),
    }
    used = {}
    for _ in range(rng.choice([1, 2, 2, 3, 4])):
        name = rng.choice([*meters, "days"])
        if name == "days":
            every, day = rng.randint(3, 60), rng.randint(0, 20)
            unit, by = "days", ByDays
            if rng.random() < 0.3:
                day, unit, by = (
                    working_days_on(day, 1),
                    "working days",
                    ByWorkingDays,
                )
            last, ends = ending(rng, day)
            given.append(Recurrence.every(every, unit, date(day), **ends))
            limits.append(by(every, day, last, counts_on))
            continue
        # (Hours to an odd hundredth, so that none falls due at midnight,
        # but where a run stops at one.)
        more = rng.randint(1, 40)
        if name == "hours":
            more = round(rng.uniform(4, 900), 1) + 0.037
            if at_stops:
                more = meters[name].as_a_run_stops(rng) or more
        base = READINGS[name]
        if rng.random() < 0.25:
            # Given readings, each with a day by which it is due, or none.
            many, by = rng.randint(1, 4), rng.random() < 0.6
            at = np.cumsum([rng.randint(1, 40) * more for _ in range(many)])
            at = [float(base - since[name] * (not never) + x) for x in at]
            days = sorted(rng.sample(range(-20 * never, DAYS + 40), many))
            dates = [date(day) for day in days] if by else None
            given.append(Usage.at(at, name, by=dates))
            jobs = zip(at, days if by else [DAYS + 1] * many)
            limits.append(AtReadings(meters[name], list(jobs)))
            used[name] = base - since[name]
            continue
        every, first = since[name] / late + more, None
        if never:
            first, every = base + more, every + rng.randint(0, 200)
        given.append(Usage(every, name, first=first))
        due = base - since[name] + every if first is None else first
        limits.append(ByUse(meters[name], every, due, counts_on))
        used[name] = base - since[name]
    kw = {}
    if used and not never:
        one = len(used) == 1 and rng.random() < 0.5
        kw["last_done_reading"] = next(iter(used.values())) if one else used
    visits = None
    if rng.random() < 0.4:
        gap = rng.choice([1, 2, 5, 7, 14])
        day = rng.randint(0, gap)
        last, ends = ending(rng, day)
        kw["visits"] = Recurrence.every(gap, "days", date(day), **ends)
        visits = range(day, min(DAYS + gap, last + 1), gap)
    made = Task("t", every=given[0], also=given[1:], resets=resets, **kw)
    return made, limits, visits


@pytest.mark.parametrize("seed", range(6))
def test_random_tasks_on_random_duties(seed):
    rng = random.Random(seed)
    # From seed 4, hours that fall due just as a run stops: then, and not as
    # the next one starts, a weekend on.
    at_stops = seed >= 4
    count = late = 0
    for _ in range(60):
        duty = Duty(rng)
        meters = {}
        for name in duty.plan.meters():
            added = getattr(duty, name)
            meters[name] = Meter(READINGS[name], added, name == "starts")
            asked = [rng.randrange(duty.read, END) for _ in range(12)]
            for minute in [duty.read, END, *asked]:
                got = duty.forecast.at(moment(minute))[name]
                assert got == pytest.approx(meters[name].at(minute), abs=1e-6)
            # Each month's: a start as the forecast starts is its first's.
            days = [31, 59, 90, 120]  # to the first of February, ..., May
            edges = [duty.read, *(DAY * day for day in days), END]
            each = [added[a:b].sum() for a, b in zip(edges, edges[1:])]
            each[0] += duty.first * (name == "starts")
            got = duty.forecast.by_period("month").usage[name]
            assert got == pytest.approx(each, abs=1e-6)
            # A forecast that ends as a run starts reads the same there.
            begins = np.flatnonzero(duty.starts)
            if begins.size:
                end = moment(int(begins[begins.size // 2]))
                short = duty.plan.forecast(
                    moment(duty.read), end, readings=duty.forecast.readings
                )
                got = short.at(end)[name]
                want = duty.forecast.at(end)[name]
                assert got == pytest.approx(want, abs=1e-6)
        if duty.weight < 1.0:
            meters.pop("starts", None)  # an expected count, not a number
        for _ in range(3):
            made, limits, visits = task(rng, meters, at_stops)
            due = made.due(date(0), date(DAYS - 1), usage=duty.forecast)
            want = walk(limits, visits)
            keys = ["every", "also", "also 2", "also 3"]
            assert [
                (str(day), str(on), key)
                for day, on, key in zip(due.dates, due.done, due.limits)
            ] == [(date(day), date(on), keys[k]) for day, on, k, _ in want]
            assert due.overdue == any(t < 0 for *_, t in want)
            for got, (_, _, _, t) in zip(due.moments, want):
                if t >= 0:
                    assert abs(got - moment(float(t))) < timedelta(seconds=1)
            count += due.count
            late += due.overdue
    assert count > 1_000 and late > 10
