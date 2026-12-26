"""Random tasks on random duty plans against the duty walked a minute at a
time, by the guide's words and not the code's: which minutes the equipment
runs, what its meters read, and when each task falls due and is done
(UC-31, UC-32, UC-100, UC-102, UC-103, UC-107 to UC-110, UC-190, UC-191,
UC-193, UC-195 and UC-196 of ``repyability/schedule/README.md``)."""

import json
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
        # (The last minute before the first day is walked for this alone.)
        self.was_off = False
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
                self.was_off |= a < 0 <= b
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
                back = self.off[minute - 1] if minute else self.was_off
                if back or (starts and minute == a):
                    self.starts[minute] += self.weight


class Meter:
    """What a meter reads at any time, and when it gets to a reading."""

    def __init__(self, base, added, jumps):
        self.added, self.jumps = added, jumps
        # At the start of each minute (starts: before the one in it).
        self.reading = base + np.r_[0.0, np.cumsum(added)]

    def at(self, t):
        if self.jumps:
            return self.reading[min(int(t) + 1, self.added.size)]
        t = min(max(t, 0), self.added.size)
        k = min(int(t), self.added.size - 1)
        return self.reading[k] + (t - k) * self.added[k]

    def reaches(self, x):
        k = int(np.searchsorted(self.reading, x - NEAR))
        if k == self.reading.size:
            return None
        if k == 0:
            return -1  # before the first day: overdue
        if self.jumps:
            return k - 1
        a, b = self.reading[k - 1 : k + 1]
        # (A hundred-thousandth of a minute from a whole one is it, as the sum
        # above rounds: a run that stops at midnight does not stop the day
        # before.)
        at = float(k - 1 + (x - a) / (b - a))
        whole = float(round(at))
        return whole if abs(at - whole) <= 1e-5 else at

    def as_a_run_stops(self, rng):
        """What it adds up to by a minute at which a run stops, if one
        does."""
        on = self.added > 0
        stops = np.flatnonzero(on[:-1] & ~on[1:]) + 1
        if not stops.size:
            return None
        return math.fsum(self.added[: rng.choice(stops.tolist())])


# ----------------------------------------------------- limits, by the guide


#: A reading this near, by the sums' rounding, is one the meter has got to.
NEAR = 1e-7  # hours


class Window:
    """How early and how late work may be done, each in days or of a meter."""

    def __init__(self, early=("days", 0), late=("days", 0)):
        self.sides = early, late

    def lies(self, days, use):
        """Where work so many days and so much use past its due point is: -1
        too early, 0 inside, 1 too late."""
        past = {"days": days, "use": use}
        (early, e), (late, l) = self.sides
        if -past[early] > e + NEAR:
            return -1
        return int(past[late] > l + NEAR)


class Limit:
    """What every limit does as its task is done (``resets=``)."""

    window = Window()
    first = None  # when its task is first due, where that is not its own

    def begin(self, t, reading, meter):
        self.first = t

    def skip(self, t):
        """The visit due at ``t`` is left out: on to its next point after,
        if it was due by that day."""
        due = self.next() if self.first is None else self.first
        self.first = None
        if due is None or due // DAY > t // DAY:
            return
        self.on()
        while (due := self.next()) is not None and (
            due < t or (self.by_day() and due // DAY <= t // DAY)
        ):
            self.on()

    def by_day(self):
        return False

    def named(self):
        """The reading its next visit is called by; None for its day."""
        return None

    def keeps(self, lies):
        """Whether it goes on from its own due point: always, never, or by
        whether the work was in its window (or late, where the law has it)."""
        if self.resets == "window":
            return lies == 0
        return lies >= 0 if self.resets == "due" else not self.resets


class ByUse(Limit):
    """Due at a reading, then every so much of the meter, until a last day or
    so many times: on from what it reads when the task is done, or keeping to
    its own readings."""

    def __init__(self, meter, every, due, resets, last=END, left=END):
        self.meter, self.every, self.resets = meter, every, resets
        self.due, self.last, self.left = due, last, left
        self.count = left

    def named(self):
        return self.due

    def lies(self, t):
        due = self.meter.reaches(self.due)
        due = due if self.first is None else self.first
        if due is None:
            return -1
        if t > END and any(unit == "use" for unit, _ in self.window.sides):
            return 1  # after what is known of its use
        days = t // DAY - due // DAY
        return self.window.lies(days, self.meter.at(t) - self.due)

    def next(self):
        t = self.meter.reaches(self.due) if self.left > 0 else None
        return None if t is None or t // DAY > self.last else t

    def begin(self, t, reading, meter):
        super().begin(t, reading, meter)
        self.due = reading if meter is self.meter else self.meter.at(t)

    def done(self, t):
        self.go_on(self.meter.at(t), self.lies(t))
        self.first = None

    def on(self):
        self.due += self.every
        self.left -= 1

    def restart(self, t, reading, number):
        self.first, self.left = None, self.count - number + 1
        self.due = self.every + reading

    def go_on(self, now, lies):
        if not self.keeps(lies):
            self.left -= self.due <= now + NEAR
            self.due = now + self.every
        elif self.resets:  # in its window: this one is done, early or not
            now = max(now, self.due)
        while self.due <= now + NEAR:
            self.on()


class AtReadings(Limit):
    """Due once at each of a few readings, or on its own day where the meter
    is not there by then."""

    resets = False

    def __init__(self, meter, jobs):
        self.meter, self.jobs = meter, jobs

    def lies(self, t):
        due = self.next() if self.first is None else self.first
        return self.window.lies(t // DAY - due // DAY, 0.0)

    def next(self):
        if not self.jobs:
            return None
        reading, day = self.jobs[0]
        times = [self.meter.reaches(reading), day * DAY]
        return min(t for t in times if t is not None)

    def by_day(self):
        reading, day = self.jobs[0]
        t = self.meter.reaches(reading)
        return t is None or day * DAY <= t

    def skip(self, t):
        self.first = None  # (its jobs are due when they are, whatever is not)
        super().skip(t)

    def on(self):
        self.jobs.pop(0)

    def named(self):
        return None if self.by_day() else self.jobs[0][0]

    def restart(self, t, reading, number):
        self.go_on(reading, t)

    def done(self, t):
        self.go_on(self.meter.at(t), t)

    def go_on(self, now, t):
        self.first = None
        while self.jobs:
            reading, day = self.jobs[0]
            if reading > now + NEAR and day > t // DAY:
                return
            self.jobs.pop(0)


class ByDays(Limit):
    """Due on a day, then every so many days until a last one, or so many
    times: on from the day the task is done, or keeping to its own days."""

    def __init__(self, every, day, last, resets, left=END):
        self.every, self.day, self.resets = every, day, resets
        self.last, self.left = last, left
        self.count = left

    def next(self):
        over = self.day > self.last or self.left <= 0
        return None if over else self.day * DAY

    def begin(self, t, reading, meter):
        self.day = int(t // DAY)

    def after(self, day):
        return day + self.every

    def by_day(self):
        return True

    def on(self):
        self.day = self.after(self.day)
        self.left -= 1

    def restart(self, t, reading, number):
        self.day, self.left = (
            self.after(int(t // DAY)),
            self.count - number + 1,
        )

    def lies(self, t):
        return self.window.lies(t // DAY - self.day, 0.0)

    def done(self, t):
        day = int(t // DAY)
        if not self.keeps(self.lies(t)):
            self.left -= self.day <= day
            self.day = self.after(day)
        elif self.resets:
            day = max(day, self.day)
        while self.day <= day:
            self.on()


class ByWorkingDays(ByDays):
    """The same, in working days, first due on one."""

    def after(self, day):
        return working_days_on(day, self.every)


class First:
    """When a task not yet done is first due, whatever its limits say: on a
    day, or as a meter reads so much."""

    def __init__(self, day=None, reading=None, meter=None):
        self.day, self.reading, self.meter = day, reading, meter

    def next(self):
        if self.day is None:
            return self.meter.reaches(self.reading)
        return self.day * DAY


class Most:
    """The most there may be between two times: days, or of a meter, which
    read ``since`` when the task was last done (None: not known)."""

    def __init__(self, days, meter=None, since=None):
        self.most, self.meter, self.since = days, meter, since

    def now(self, t):
        return t // DAY if self.meter is None else self.meter.at(t)

    def past(self, t):
        known = self.since is not None
        return known and self.now(t) - self.since > self.most + NEAR


class Met:
    """What the visits meet, drawn as they are walked: some put off, some left
    out, and one restart; and that as the call takes it."""

    def __init__(self, rng, often, meters, limits):
        self.rng, self.often = rng, often
        self.deferred, self.skipped, self.seen = [], [], []
        self.at, self.given, self.number = None, {}, rng.randint(1, 3)
        if rng.random() < 0.6:
            return
        # Again from a day, or as a meter gets to a reading; before the first
        # day, a day and what the meters read then.
        at, given = rng.randint(-30, 90) * DAY, None
        read = {m: float(each.at(max(at, 0))) for m, each in meters.items()}
        if at < 0:
            read = {m: x - rng.randint(0, 50) for m, x in read.items()}
            given = {**read, "date": date(at // DAY)}
        elif meters and rng.random() < 0.5:
            # (To an odd fraction, so that it is got to at no midnight.)
            m = rng.choice([*meters])
            x = int(read[m]) + (m == "hours") * 0.4321
            t = meters[m].reaches(x)
            if t is not None and t >= 0:
                at = t
                read = {k: float(y.at(at)) for k, y in meters.items()}
                read[m], given = x, {m: x}
        self.at, self.read = at, read
        self.given = {
            "restarted": (given or date(int(at // DAY)), self.number)
        }

    def restarts(self, t):
        """Whether the clock starts again before what is due at ``t``."""
        return self.at is not None and (t is None or self.at <= max(t, 0))

    def visit(self, t, reading):
        """What the visit due at ``t`` meets: None, ``"skipped"``, or the day
        it is put off to."""
        which = date(int(t // DAY)) if reading is None else float(reading)
        # (A name is the first visit's that has it.)
        named = any(
            which == x if reading is None else abs(reading - x) < 1
            for x in self.seen
            if isinstance(x, type(which))
        )
        self.seen.append(which)
        if named or self.rng.random() >= self.often:
            return None
        if self.rng.random() < 0.5:
            self.skipped.append(which)
            return "skipped"
        day = max(int(t // DAY), -1) + self.rng.randint(1, 30)
        self.deferred.append([which, date(day)])
        return day

    def asked(self):
        """The changes, as given."""
        moved = dict(deferred=self.deferred, skipped=self.skipped)
        return {**{k: v for k, v in moved.items() if v}, **self.given}


def walk(limits, visits, last=False, first=None, most=(), met=None):
    """Each time the task falls due: the day, the day it is done, the limit
    that set it and when. The first limit reached does (at one moment, the
    first given), or with ``last`` the last of them, once all are. Where it
    is ``first`` due on a day before the first one, that and what falls due
    from it until then were done when due. It is done then, or at the start
    of the day of the first visit after that day; with no visit left it is
    not done. One due before the first day is done at its start. With each,
    whether that is in the window of the limit that set it, and whether it is
    past the ``most`` there may be since it was last done. What it ``met``
    goes first: one left out is not done, one put off is done as that day
    starts, and a restart counts every limit again."""
    out = []
    taken = first is not None and first.day is not None
    if first is not None:
        # Until then none of its limits has a say.
        t = first.next()
        if t is None and (met is None or met.at is None):
            return out
        for limit in limits if t is not None else []:
            limit.begin(t, first.reading, first.meter)
    while True:
        reached = [(limit.next(), k) for k, limit in enumerate(limits)]
        reached = [r for r in reached if r[0] is not None and r[0] < END]
        if met is not None and met.at is not None:
            t = None
            if first is not None:
                t = first.next()
            elif reached and not (last and len(reached) < len(limits)):
                t = (max if last else min)(reached)[0]
            if met.restarts(t) and not (taken and t is not None and t < 0):
                for limit in limits:
                    m = getattr(limit, "meter", None)
                    jumps = m is not None and m.jumps
                    read = met.read.get("starts" if jumps else "hours")
                    limit.restart(met.at, read, met.number)
                for one in most:
                    one.since = met.at // DAY
                    if one.meter is not None:
                        jumps = one.meter.jumps
                        one.since = met.read["starts" if jumps else "hours"]
                first = met.at = None
                taken = False  # since then it is as if it was done then
                continue
        if first is not None:
            t, k = first.next(), 0
        elif not reached or (last and len(reached) < len(limits)):
            return out
        else:
            t, k = min(reached)
            if last:
                t = max(reached)[0]
                k = min(k for at, k in reached if at == t)
        if t >= END:
            return out
        begun, first = first, None
        if t < 0 and taken:
            for limit in limits:
                limit.done(t)
            for one in most:
                one.since = one.now(t) if one.meter is None else None
            continue
        day = on = int(t // DAY)
        moved = None
        if met is not None:
            reading = limits[k].named()
            if begun is not None:
                reading = begun.reading
            moved = met.visit(t, reading)
        if moved == "skipped":
            for limit in limits:
                limit.skip(t)
            continue
        if moved is not None:
            on = moved
        elif day < 0:
            on = 0
        elif visits is not None:
            on = next((v for v in visits if v >= day), DAYS)
        if on >= DAYS:
            return out
        done = t if on == day else on * DAY
        past = any(one.past(done) for one in most)
        out.append((day, on, k, t, limits[k].lies(done) == 0, past))
        for limit in limits:
            limit.done(done)
        for one in most:
            one.since = one.now(done)


def around(rng, rule, limit, never):
    """A random window for a limit, as given and as it is walked."""

    def side():
        some = rng.randint(0, 40)
        by_use = isinstance(rule, Usage) and not rule.readings
        kind = rng.choice(["days", "use", "share"])
        if kind == "days" or not (by_use or isinstance(limit, ByDays)):
            # (Days are not judged on readings alone.)
            some = some if never or not by_use else 0
            return some, ("days", some)
        if kind == "use" and by_use:
            return Usage(some + 0.0123, rule.meter), ("use", some + 0.0123)
        if isinstance(limit, ByWorkingDays):
            return some, ("days", some)
        part = limit.every * some / 100
        return f"{some}%", ("use" if by_use else "days", int(part + 1e-9))

    early, late = side(), side()
    if rng.random() < 0.3:
        return early[0], Window(early[1], early[1])
    return (early[0], late[0]), Window(early[1], late[1])


def task(rng, meters, at_stops):
    """A random task of one to four limits, and its limits for ``walk``;
    ``at_stops``, one by the hours first falls due just as a run stops."""
    resets = rng.choice([None, True, False, "window", "due"])
    counts_on = True if resets is None else resets
    given, limits, kw, tolerance = [], [], {}, {}
    # Last done at a reading of each meter, some overdue since, or never
    # (each limit by use then has a first reading of its own).
    never = rng.random() < 0.35
    late = rng.choice([1, 1, 8, 8])
    since = {
        "hours": round(rng.uniform(0, 90 * late), 2),
        "starts": rng.randint(0, 6 * late),
    }
    used = {}
    starts = never and rng.random() < 0.4  # first due when it is told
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
            (last, ends), left = ending(rng, day), END
            if not ends and rng.random() < 0.3:
                left = rng.randint(1, 6)
                ends = {"count": left}
            given.append(Recurrence.every(every, unit, date(day), **ends))
            limits.append(by(every, day, last, counts_on, left))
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
        (last, ends), left = ending(rng, 20), END
        due = base - since[name] + every if first is None else first
        if never and not ends and rng.random() < 0.3:
            left = rng.randint(1, 6)
            ends = {"count": left}
        given.append(
            Usage(every, name, first=None if starts else first, **ends)
        )
        limits.append(ByUse(meters[name], every, due, counts_on, last, left))
        used[name] = base - since[name]
    if len(given) > 1 and rng.random() < 0.3:
        kw["which"] = "last"
    first = None
    if starts:
        day = rng.randint(0 if used else -60, 60)
        first, kw["first_due"] = First(day=day), date(day)
        if meters and rng.random() < 0.5:
            name = rng.choice([*meters])
            at = READINGS[name] + rng.randint(-20, 200)
            if at_stops and name == "hours":
                stop = meters[name].as_a_run_stops(rng)
                at = at if stop is None else READINGS[name] + stop
            first = First(reading=at, meter=meters[name])
            kw["first_due"] = {name: at}
    keys = ["every", "also", "also 2", "also 3"]
    for key, rule, limit in zip(keys, given, limits):
        if rng.random() < 0.7:
            tolerance[key], limit.window = around(rng, rule, limit, never)
    judged = [limit for limit in limits if isinstance(limit, ByUse)]
    if isinstance(resets, str) and used and not never:
        if judged:
            # What each was due at when it was last done, near then or not.
            near = {m: rng.choice([-40, -5, 0, 5, 40]) for m in used}
            kw["last_due_reading"] = {m: used[m] + near[m] for m in used}
            for limit in judged:
                m = "starts" if limit.meter.jumps else "hours"
                limit.due = used[m] + near[m]
                day = (near[m] < 0) - (near[m] > 0)  # that day, or another
                limit.go_on(used[m], limit.window.lies(day, -near[m]))
        else:
            resets = False
            for limit in limits:
                limit.resets = resets
    some = 0 if "last_due_reading" in kw else rng.choice([0, 3])
    kw["tolerance"] = tolerance if tolerance else some
    if not tolerance:
        for limit in limits:
            limit.window = Window(*2 * [("days", kw["tolerance"])])
    most = []
    if rng.random() < 0.5:
        most.append((Most(rng.randint(5, 60)), None))
        if meters:
            m = rng.choice([*meters])
            some = rng.randint(1, 20 if m == "starts" else 400)
            since = used[m] if m in used and not never else None
            most.append((Most(some + 0.0123, meters[m], since), m))
        kw["limit"] = [
            one.most if m is None else Usage(one.most, m) for one, m in most
        ]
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
    assert Task.from_dict(json.loads(json.dumps(made.to_dict()))) == made
    most = [one for one, _ in most]
    met = None if rng.random() < 0.5 else Met(rng, 0.2, meters, limits)
    return made, (limits, visits, "which" in kw, first, most, met)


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
        for _ in range(6):
            made, asked = task(rng, meters, at_stops)
            want = walk(*asked)
            changes = asked[-1].asked() if asked[-1] is not None else {}
            due = made.due(
                date(0), date(DAYS - 1), usage=duty.forecast, **changes
            )
            assert sum(c.status == "skipped" for c in due.changes) == len(
                changes.get("skipped", [])
            )
            keys = ["every", "also", "also 2", "also 3"]
            assert [
                (str(day), str(on), key)
                for day, on, key in zip(due.dates, due.done, due.limits)
            ] == [(date(day), date(on), keys[k]) for day, on, k, *_ in want]
            assert due.on_time == tuple(inside for *_, inside, _ in want)
            assert due.past_limit == tuple(past for *_, past in want)
            assert due.overdue == any(t < 0 for _, _, _, t, *_ in want)
            for got, (_, _, _, t, *_) in zip(due.moments, want):
                if t >= 0:
                    off = abs(got - moment(float(t)))
                    assert off < timedelta(seconds=1)
            count += due.count
            late += due.overdue
    assert count > 1_000 and late > 10
