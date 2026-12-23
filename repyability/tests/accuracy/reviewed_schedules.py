"""What a second independent review found that no problem of the schedules
reaches.

An asset's packages on random duties, each on its own counter or one for all,
with windows, limits and visits moved, walked visit by visit; how each pair of
them would meet; and the search for the best packages where it goes by sets of
them, with what may be asked of it.
"""

import functools
import math
import random
from dataclasses import replace
from datetime import datetime, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo

import dateutil.rrule
import numpy as np

from repyability.schedule import (
    DutyPlan,
    PackageTask,
    Recurrence,
    Shifts,
    Strategy,
    Task,
    Usage,
    best_packages,
)
from repyability.tests import test_schedule_walked as by_minute
from repyability.tests import test_schedule_walked_packages as by_visit
from repyability.tests.accuracy.by_day import every_way, walked
from repyability.tests.accuracy.by_rule import WEEK, a_rule
from repyability.tests.accuracy.calendar import (
    BY_DAY,
    MOMENT,
    NUMBER,
    lay,
    shaped,
    some_shifts,
    the_days,
    when_reached,
)
from repyability.tests.accuracy.on_site import (
    BEFORE,
    DAY,
    QUARTER,
    ZONES,
    Site,
    said,
)
from repyability.tests.accuracy.schedules import (
    START,
    WALKED,
    a_choice,
    offered,
)
from repyability.tests.accuracy.standard import Answer, drawn

BY_VISIT = (
    "each package walked visit by visit, on a duty walked a minute at a time, "
    "by the guide's words (test_schedule_walked_packages)"
)
STATUSES = [
    "held",
    "covered",
    "joined",
    "needs",
    "unplaced",
    "deferred",
    "skipped",
]

# -- an asset's packages ------------------------------------------------------


class Work(NamedTuple):
    """A task of a package: what it costs, its hours of labour and those out
    of use, and whether it is on a visit, by its number and the day it was
    due."""

    cost: float
    labour: float
    out: float
    on: object


def some_work(rng, name: str):
    """A random task as given, and as ``Work``: on every so many visits, or on
    those due on the dates of a rule."""
    work = Work(*(float(rng.integers(1, 90)) for _ in range(3)), None)
    kind, how = rng.choice(["nth", "days", "weekday"]), {}
    if kind == "nth":
        nth, first = (int(n) for n in rng.integers(1, 4, 2))
        how = {"every_nth": nth, "first": first}

        def on(number, day):
            return number >= first and (number - first) % nth == 0

    elif kind == "days":
        every, start = int(rng.integers(2, 5)), int(rng.integers(-9, 9))
        how["on"] = Recurrence.every(every, "days", by_minute.date(start))

        def on(number, day):
            return day >= start and (day - start) % every == 0

    else:
        weekdays = np.sort(rng.choice(7, 3, replace=False))
        words = ", ".join(by_minute.WEEK[day] for day in weekdays)
        how["on"] = Recurrence.weekly(words)

        def on(number, day):
            at = by_minute.moment(int(day) * by_minute.DAY)
            return at.weekday() in weekdays

    given = PackageTask(
        name, cost=work.cost, duration=work.labour, downtime=work.out, **how
    )
    return given, work._replace(on=on)


def attended(packages, tasks, together, last: int) -> np.ndarray:
    """What each day up to the ``last`` comes to: whether there is a stop,
    the call-out (the dearest there), the tasks' cost, their hours of labour
    and the hours out of use. ``packages`` are walked, and ``tasks`` each
    one's ``(call-out, hours, [Work])``."""
    found = np.zeros((5, last + 1))
    here: dict = {}
    for each in packages:
        for number, due, day, status, _, _ in each.visits:
            if day <= last and status not in ("covered", "skipped"):
                here.setdefault(day, []).append((each.name, number, due))
    for day, visits in here.items():
        out, call, spent, labour = [], 0.0, 0.0, 0.0
        for name, number, due in visits:
            cost, hours, works = tasks[name]
            done = [w for w in works if w.on(number, due)]
            call = max(call, cost)
            spent += sum(w.cost for w in done)
            labour += sum(w.labour for w in done)
            out.append(hours + together([0.0, *(w.out for w in done)]))
        found[:, day] = 1, call, spent, labour, together(out)
    return found


@drawn(BY_VISIT)
def visits_of_packages(rng):
    """Two to four packages on one duty or on counters of their own: what
    becomes of each visit, held, covered, joined to another, done at a
    shutdown, put off, left out or late past its limit, and what the stops
    come to."""
    chance = random.Random(int(rng.integers(2**32)))
    duties = [by_visit.duty(chance) for _ in range(rng.integers(1, 3))]
    bare, packages, usage = by_visit.strategy(chance, duties)
    changes: dict = {}
    for each in packages:
        each.walk()
        asked = each.met.asked() if each.met is not None else {}
        for what, value in asked.items():
            changes.setdefault(what, {})[each.name] = value
    tasks, given = {}, []
    for package in bare.packages:
        cost, hours = (float(x) for x in rng.integers(1, 900, 2))
        works = [
            some_work(rng, f"{package.name} {i}")
            for i in range(rng.integers(1, 4))
        ]
        tasks[package.name] = cost, hours, [work for _, work in works]
        given.append(
            replace(
                package,
                visit_cost=cost,
                downtime=hours,
                tasks=tuple(task for task, _ in works),
            )
        )
    how, together = [("longest", max), ("sum", sum)][rng.integers(2)]
    last = int(rng.integers(40, by_visit.LAST + 1))
    ask = functools.cache(
        lambda: Strategy(given).visits(
            by_minute.date(0),
            by_minute.date(last),
            usage=usage,
            downtime=how,
            **changes,
        )
    )
    names = [None, *(each.name for each in packages)]
    for k, each in enumerate(packages):
        rows = np.array(
            [
                (n, due, day, STATUSES.index(status), names.index(by), past)
                for n, due, day, status, by, past in each.visits
                if day <= last
            ],
            float,
        ).reshape(-1, 6)
        yield Answer(
            "Strategy.visits visits",
            functools.partial(
                lambda name, many: shaped(
                    [
                        x
                        for n, due, day, status, by, past in by_visit.seen(
                            ask().visits[name]
                        )
                        for x in (
                            *(n, due, day, STATUSES.index(status)),
                            *(names.index(by), past),
                        )
                    ],
                    many,
                ),
                each.name,
                rows.size,
            ),
            rows.ravel(),
            NUMBER,
        )
        moved = rows[rows[:, 3] != STATUSES.index("skipped")]
        moved = moved[:, 2] - moved[:, 1]
        counts = [np.sum(rows[:, 3] == i) for i in range(len(STATUSES))]
        yield Answer(
            "Strategy.visits packages",
            functools.partial(
                lambda name: [
                    getattr(ask().packages[name], field)
                    for field in (*STATUSES, "most_late", "past_limit")
                ],
                each.name,
            ),
            [*counts, max([0, *moved]), rows[:, 5].sum()],
            NUMBER,
        )
    stops = attended(packages, tasks, together, last)
    fields = ("stops", "visit_cost", "task_cost", "hours", "downtime")
    for field, right in zip(fields, stops.sum(axis=1)):
        yield Answer(
            f"Strategy.visits totals {field}",
            functools.partial(
                lambda field: getattr(ask().totals, field), field
            ),
            right,
            NUMBER,
        )
    months = [by_minute.month(day) for day in range(last + 1)]
    for field, right in zip(fields, stops):
        yield Answer(
            f"StrategyVisits.by_period {field}",
            functools.partial(
                lambda field: [
                    getattr(each, field) or 0.0
                    for each in ask().by_period("month").strategy
                ],
                field,
            ),
            np.bincount(months, right)[1:],
            NUMBER,
        )


def on_its_own(package):
    """A package's visits with nothing else about: ``(due, held, reading)``
    each, in minutes, and what its meter read when it was due."""
    limit, found = package.limit, []
    while (t := limit.next()) is not None and t < 4 * by_minute.END:
        found.append((t, max(t, 0), limit.named()))
        limit.done(max(t, 0))
    return found


@drawn(BY_VISIT)
def how_packages_meet(rng):
    """The same packages, each on its own clock: how often each two of them
    fall together, or in the window of the one with more visits, and how near
    they come."""
    chance = random.Random(int(rng.integers(2**32)))
    duties = [by_visit.duty(chance) for _ in range(rng.integers(1, 3))]
    made, packages, usage = by_visit.strategy(chance, duties)
    last = int(rng.integers(40, by_visit.LAST + 1))
    ask = functools.cache(
        lambda: (
            made.alignment(
                by_minute.date(0), by_minute.date(last), usage
            ).pairs
        )
    )
    day, own = by_minute.DAY, [on_its_own(each) for each in packages]
    inside = [
        [visit for visit in visits if visit[1] // day <= last]
        for visits in own
    ]
    pairs = [(i, j) for j in range(len(own)) for i in range(j)]
    for k, (i, j) in enumerate(sorted(pairs)):
        longer, shorter = (
            (i, j) if len(inside[i]) <= len(inside[j]) else (j, i)
        )
        limit, gaps, within = packages[shorter].limit, [], 0
        meter = getattr(limit, "meter", None)
        for _, at, _ in inside[longer]:
            apart = [due // day - at // day for due, _, _ in own[shorter]]
            if apart:
                gaps.append(min(apart, key=lambda gap: (abs(gap), gap)))
            within += any(
                limit.window.lies(
                    at // day - due // day,
                    0.0 if meter is None else meter.at(at) - reading,
                )
                == 0
                for due, _, reading in own[shorter]
            )
        misses = [abs(gap) for gap in gaps if gap]
        for field, right in (
            ("count", len(inside[longer])),
            ("dates", [at // day for _, at, _ in inside[longer]]),
            ("offsets", gaps),
            ("same_day", gaps.count(0)),
            ("within_window", within),
            ("nearest_miss", min(misses, default=-1)),
        ):
            yield Answer(
                f"Strategy.alignment {field}",
                functools.partial(_met, ask, k, field, np.size(right)),
                right,
                NUMBER,
            )


def _met(ask, k: int, field: str, many: int):
    """A ``field`` of the ``k``-th pair, in days."""
    pair = ask()[k]
    given = len(pair.dates) if field == "count" else getattr(pair, field)
    if field == "dates":
        given = [(on - by_minute.START.date()).days for on in given]
    if field in ("dates", "offsets"):
        return shaped([x for x in given if x is not None], many)
    return -1 if given is None else given


# -- the best packages, searched by sets of them ------------------------------


@drawn("every strategy there is, " + WALKED)
def packages_searched_by_sets(rng):
    """Up to four tasks in up to four packages beside a yearly one that is
    held whatever is chosen, too many ways to price them all: tasks that go
    together or never meet, a limit on the hours or on how many packages. The
    strategy given costs what it says, none allowed costs less than its
    ``bound``, and where it is ``proven`` none costs less than it does."""
    rounds, jobs, may, lives = a_choice(rng, most=4)
    names = [job.name for job in jobs]
    ways = math.prod(len(names) for names in may.values())
    asked: dict = {"tries": int(rng.integers(1, max(ways, 2)))}
    # The one that is held whatever is chosen, with a task of its own.
    if rng.random() < 0.5:
        kept = replace(
            rounds[0], name="Kept", every=int(rng.integers(90, 366))
        )
        own = replace(jobs[0], name="Own", loses=None, fails=None, nth=1)
        rounds = [
            kept,
            *(replace(r, joins=(*r.joins, "Kept")) for r in rounds),
        ]
        jobs, may = [*jobs, own], {**may, "Own": ("Kept",)}
        _, (package, *_) = offered([kept], [], {})
        task = PackageTask(
            "Own", cost=own.cost, downtime=own.hours, first=own.first
        )
        asked["fixed"] = [replace(package, tasks=(task,))]
    both = [tuple(rng.permutation(names)[:2])] if len(names) > 2 else []
    how = str(rng.choice(["together", "apart", "most", "limit", "nothing"]))
    if how in ("together", "apart"):
        asked[how] = both
    if how == "most":
        asked["most"] = int(rng.integers(1, len(rounds) + 1))
    days = int(rng.integers(200, 500))
    least = str(rng.choice(["cost", "downtime"]))
    words, together = [("longest", max), ("sum", sum)][rng.integers(2)]

    def value(found) -> float:
        return found.cost if least == "cost" else found.hours

    allowed = []
    for places in every_way(jobs, may):
        if how == "together" and any(places[a] != places[b] for a, b in both):
            continue
        if how == "most":
            if len({*places.values()} - {"Kept"}) > asked["most"]:
                continue
        found = walked(rounds, jobs, places, days, together)
        if how != "apart" or not any(found.meet(pair) for pair in both):
            allowed.append((places, found))
    if how == "limit":
        # Between the least hours there are and the most.
        hours = sorted(found.hours for _, found in allowed)
        limit = float(rng.choice(hours)) + 1e-6
        asked["downtime_limit"] = limit
        allowed = [each for each in allowed if each[1].hours <= limit]
    if not allowed:
        return  # (which it refuses)
    right = min(value(found) for _, found in allowed)
    ours = [job for job in jobs if job.name != "Own"]
    theirs = [each for each in rounds if each.name != "Kept"]
    tasks, packages = offered(theirs, ours, may, lives)

    def ask():
        try:
            return best_packages(
                tasks,
                packages,
                START,
                START + timedelta(days - 1),
                least=least,
                downtime=words,
                **asked,
            )
        except ValueError as none:
            # (Where the search meets no strategy that keeps to them.)
            raise NotImplementedError(str(none)) from none

    once = functools.cache(ask)

    def said(what: str) -> float:
        best = once()
        places = {
            job: name for name, them in best.packages.items() for job in them
        }
        mine = value(walked(rounds, jobs, places, days, together))
        if what == "its own":
            return getattr(best, least) - mine
        if what == "allowed":
            return any(places == each for each, _ in allowed)
        if what == "proven":
            return max(getattr(best, least) - right, 0.0) * best.proven
        return max(best.bound - right, 0.0)

    for what in ("its own", "allowed", "proven", "bound"):
        yield Answer(
            f"best_packages {least} by sets, {what}",
            functools.partial(said, what),
            float(what == "allowed"),
            right if what != "allowed" else 1.0,
        )


# -- a rule on its own --------------------------------------------------------


@drawn(BY_DAY)
def dates_of_a_rule(rng):
    """The dates of a rule of any kind, moved, left out, in a season, up to a
    day or so many of them: those in a period, the first from a day, which
    number one is, and the same rule written as text for a calendar."""
    days = the_days(14)
    rule = a_rule(rng, days, counted=True)
    start = int(rng.integers(0, 2500))
    end = start + int(rng.integers(1, 1500))
    period = days.date(start), days.date(end)
    right = rule.falls(rule.anchor, start, end + 1)

    def numbered(dates):
        return shaped([days.of(day) for day in dates], right.size)

    given = rule.given
    yield Answer(
        "Recurrence.dates count",
        lambda: len(given.dates(*period)),
        right.size,
        NUMBER,
    )
    yield Answer(
        "Recurrence.dates",
        lambda: numbered(given.dates(*period)),
        right,
        NUMBER,
    )
    asked = [int(day) for day in rng.integers(start, end + 1, 4)]
    asked += [int(day) for day in right[:2]]
    after = [rule.after(rule.anchor, day) for day in asked]

    def known(day) -> int:
        """A day of those looked at (-1 for one after them, or none)."""
        return days.of(day) if days.of(day) < days.size else -1

    yield Answer(
        "Recurrence.after",
        lambda: [known(given.after(days.date(day))) for day in asked],
        [-1 if day is None else day for day in after],
        NUMBER,
    )
    yield Answer(
        "Recurrence.includes",
        lambda: [given.includes(days.date(day)) for day in asked],
        np.isin(asked, right),
        NUMBER,
    )
    if rule.anchor is not None:
        first = rule.falls(rule.anchor, 0, end + 1)
        yield Answer(
            "Recurrence.number",
            lambda: [given.number(days.date(day)) for day in asked],
            [np.sum(first <= day) for day in asked],
            NUMBER,
        )
    try:
        text = given.to_rrule(None if rule.anchor is not None else period[0])
    except ValueError:
        return  # (which no calendar can say)
    read = dateutil.rrule.rrulestr(text, forceset=True)
    low, high = (datetime.fromisoformat(day) for day in period)
    yield Answer(
        "Recurrence.to_rrule count",
        lambda: len(read.between(low, high, inc=True)),
        right.size,
        NUMBER,
    )
    yield Answer(
        "Recurrence.to_rrule",
        lambda: numbered(
            each.date() for each in read.between(low, high, inc=True)
        ),
        right,
        NUMBER,
    )


# -- tasks by use, and from when they were due --------------------------------


def has_run(runs, chance: float, at: int) -> int:
    """The most quarters of an hour that ``runs``, each going ahead with a
    ``chance`` or not at all, are as likely as not to have made by ``at``."""
    ran = np.ones(1)
    for low, high in runs:
        made = min(high, at) - low
        if made > 0:
            none = np.zeros(made)
            ran = (1 - chance) * np.r_[ran, none] + chance * np.r_[none, ran]
    return int(np.flatnonzero(np.cumsum(ran[::-1])[::-1] >= 0.5)[-1])


@drawn("the hours run by each run's end, for each number of them that go on")
def tasks_where_whole_runs_are_lost(rng):
    """A task every so many hours that waits for a day of the week, on
    equipment whose runs each go ahead only by chance: it counts again from
    what the meter reads by then, as likely as not."""
    site = Site(ZONES[int(rng.integers(len(ZONES)))])
    given, week = some_shifts(rng)
    chance = round(float(rng.uniform(0.2, 0.99)), 3)
    first, long = int(rng.integers(5, 200)), int(rng.integers(30, 150))
    begin, end = (int(site.when(day, 0)) for day in (first, first + long))
    runs = [
        (max(low, begin), min(high, end))
        for low, high in lay(site, week)
        if high > begin and low < end
    ]
    planned = sum(high - low for low, high in runs) / 4
    every = round(planned * chance / float(rng.uniform(1.5, 12)), 2) + 0.013
    weekday = int(rng.integers(7))
    ask = functools.cache(
        lambda: Task(
            "service",
            every=Usage(every, "hours"),
            last_done_reading=500.0,
            visits=Recurrence.weekly(WEEK[weekday]),
        ).due(
            said(first).date(),
            said(first + long - 1).date(),
            usage=DutyPlan(
                Shifts(given),
                time_zone=site.zone,
                utilisation=chance,
                lost="runs",
            ).forecast(
                said(first), said(first + long), readings={"hours": 500.0}
            ),
        )
    )
    reached, moments, done = 4 * every, [], []
    while True:
        at = when_reached(runs, chance, reached)[1]
        if at < 0:
            break
        day = int(site.clock[int(at)] // DAY - BEFORE)
        visit = day + (weekday - said(day).weekday()) % 7
        if visit >= first + long:
            break
        # (By the clock on the wall, as a task's dates are.)
        moment = site.instant(at)
        if site.zone is not None:
            moment = moment.astimezone(ZoneInfo(site.zone))
        moments.append((moment.replace(tzinfo=None) - said(0)) / QUARTER)
        done.append(visit)
        if visit > day:
            reached = has_run(runs, chance, int(site.when(visit, 0)))
        reached += 4 * every
    many = len(done)
    for field, right, off in (
        ("count", many, NUMBER),
        ("moments", moments, MOMENT),
        ("done", done, NUMBER),
    ):

        def of(field=field):
            found = getattr(ask(), field)
            if field == "moments":
                return shaped([(t - said(0)) / QUARTER for t in found], many)
            if field == "done":
                return shaped(
                    [(day - said(0).date()).days for day in found], many
                )
            return found

        yield Answer(f"Task.due {field}, whole runs lost", of, right, off)


@drawn(BY_DAY)
def counted_from_when_it_was_due(rng):
    """A task every so many days, weeks or months with a window in days or as
    a share of that, last done early, late or in it: the next counts from when
    it was due, or from when it was done."""
    days = the_days(14)
    unit = str(rng.choice(["days", "weeks", "months"]))
    every = int(rng.integers(1, {"days": 200, "weeks": 30}.get(unit, 15)))
    every += 10 * (unit == "days")
    due = int(rng.integers(900, 1100))

    def on(day: int, times: int) -> int:
        """So many intervals from a day (or back)."""
        if unit != "months":
            return day + times * every * (7 if unit == "weeks" else 1)
        count = days.count[day] + times * every
        start = int(np.searchsorted(days.count, count))
        return start + min(days.day[day], days.long[start]) - 1

    took = due - on(due, -1)
    sides, given = [], []
    for _ in range(2):
        if rng.random() < 0.4:
            share = int(rng.integers(1, 50))
            given.append(f"{share}%")
            sides.append(took * share // 100)
        else:
            sides.append(int(rng.integers(0, max(took // 2, 1))))
            given.append(sides[-1])
    early, late = sides
    off = int(rng.integers(-2 * early - 3, 2 * late + 4))
    off = max(
        int(rng.choice([off, -early, late, -early - 1, late + 1])), -took
    )
    done, how = due + off, str(rng.choice(["window", "due"]))
    kept = -early <= off <= late or (how == "due" and off > late)
    since = due if kept else done
    start, end = done + 1, done + int(rng.integers(50, 1500))
    dates, n = [], 1
    while (day := on(since, n)) <= end:
        dates += [day] if day > done else []
        n += 1
    most = int(rng.integers(max(took // 2, 1), 2 * took + 2))
    ask = functools.cache(
        lambda: Task(
            "service",
            every=Recurrence.every(every, unit, days.date(due)),
            tolerance=tuple(given),
            resets=how,
            limit=most,
            last_done=days.date(done),
            last_due=days.date(due),
        ).due(days.date(start), days.date(end))
    )
    many = len(dates)
    yield Answer("Task.due count", lambda: ask().count, many, NUMBER)
    yield Answer(
        "Task.due dates",
        lambda: shaped([days.of(day) for day in ask().dates], many),
        dates,
        NUMBER,
    )
    yield Answer(
        "Task.due past_limit",
        lambda: shaped(ask().past_limit, many),
        np.diff([done, *dates]) > most,
        NUMBER,
    )
