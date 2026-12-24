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
import surpyval as surv

from repyability import Opportunity
from repyability.maintenance import Restoration
from repyability.schedule import (
    CalendarContext,
    Condition,
    Continuous,
    DutyPlan,
    HazardRatio,
    PackageTask,
    Recurrence,
    Services,
    Shifts,
    Strategy,
    Task,
    Usage,
    UsageForecast,
    best_packages,
    shutdown_spec,
    task_value,
)
from repyability.tests import test_schedule_walked as by_minute
from repyability.tests import test_schedule_walked_packages as by_visit
from repyability.tests.accuracy.by_day import every_way, walked
from repyability.tests.accuracy.by_rule import WEEK, a_rule
from repyability.tests.accuracy.calendar import (
    BY_DAY,
    MOMENT,
    NUMBER,
    YEAR,
    Plant,
    lay,
    of_money,
    shaped,
    some_shifts,
    the_days,
    when_reached,
)
from repyability.tests.accuracy.lives import integral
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
    a_quick_life,
)
from repyability.tests.accuracy.schedules import a_rule as by_date
from repyability.tests.accuracy.schedules import in_place, offered, run_through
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
    """A task of a package: its name, what it costs, its hours of labour and
    those out of use, whether it is on a visit, by its number and the day it
    was due, and the task it does the work of where both are at a stop."""

    name: str
    cost: float
    labour: float
    out: float
    on: object
    covers: tuple = ()


def some_work(rng, name: str):
    """A random task as given, and as ``Work``: on every so many visits, or on
    those due on the dates of a rule."""
    work = Work(name, *(float(rng.integers(1, 90)) for _ in range(3)), None)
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
        held = [
            (name, [w for w in tasks[name][2] if w.on(number, due)])
            for name, number, due in visits
        ]
        left = {n for _, works in held for w in works for n in w.covers}
        for name, works in held:
            cost, hours, _ = tasks[name]
            done = [w for w in works if w.name not in left]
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
    for _ in range(4):
        yield from _visits(rng)


def _visits(rng):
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
    if rng.random() < 0.5:
        # One of the first package's does the work of one of the last's.
        *_, work = tasks[given[-1].name][2]
        (own, *others), theirs = given[0].tasks, tasks[given[0].name][2]
        covers = [work.name]
        if rng.random() < 0.5:
            covers = [(given[-1].name, work.name)]
        own = replace(own, covers=covers)
        given[0] = replace(given[0], tasks=(own, *others))
        theirs[0] = theirs[0]._replace(covers=(work.name,))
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
    for _ in range(3):
        yield from _meetings(rng)


def _meetings(rng):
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
    # One that may be moved no further goes in the packages that do not.
    job, window = jobs[0].name, tuple(int(n) for n in rng.integers(4, 15, 2))
    still = tuple(
        one.name
        for one in rounds
        if one.name in may[job]
        and (one.early <= window[0] and one.late <= window[1])
    )
    moves = bool(still) and rng.random() < 0.5
    may[job] = still if moves else may[job]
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
        # (Which it refuses: another is drawn.)
        yield from packages_searched_by_sets(rng)
        return
    right = min(value(found) for _, found in allowed)
    ours = [job for job in jobs if job.name != "Own"]
    theirs = [each for each in rounds if each.name != "Kept"]
    tasks, packages = offered(theirs, ours, may, lives)
    if moves:
        any_of_them = tuple(one.name for one in theirs)
        tasks[0] = replace(tasks[0], window=window)
        if set(still) == {
            one.name
            for one in theirs
            if one.early <= window[0] and one.late <= window[1]
        }:
            tasks[0] = replace(tasks[0], packages=any_of_them)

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
    for _ in range(25):
        yield from _dates(rng)


def _dates(rng):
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
    for _ in range(4):
        yield from _with_runs_lost(rng)


def _with_runs_lost(rng):
    site = Site(ZONES[int(rng.integers(len(ZONES)))])
    given, week = some_shifts(rng)
    # (Not a half: many an hour is then as likely as not, to the last bit.)
    chance = round(float(rng.uniform(0.2, 0.99)), 3) + 0.0004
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
    for _ in range(15):
        yield from _since_due(rng)


def _since_due(rng):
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


# -- what a service leaves ----------------------------------------------------


def on_condition(scale, shape, by):
    """A Weibull life whose hazard is ``exp(by z)`` times as high at a
    covariate ``z``."""
    fitted = surv.WeibullPH.fit(
        np.array([500.0, 1000.0, 1500.0, 125.0, 250.0, 375.0]),
        Z=np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]]),
    )
    return fitted.with_params([scale, shape, by])


@drawn("the hazard run through, from one service to the next")
def what_a_service_leaves(rng):
    """A unit repaired where it stands and serviced on its dates, simulated:
    each service leaves it younger, or new every so many, or its hazard lower
    for a while, or lowest at first and rising until the next. How often it
    fails, with the services and without, and what that costs."""
    kind = str(rng.choice(["younger", "to an age", "for a while", "rising"]))
    long = int(rng.integers(200, 900))
    runs, most, often = 150, 12, 20
    if kind == "rising":
        # (Each life drawn takes many times as long, and with the services.)
        runs, most, often = 10, 2, long // 4
    gap = int(rng.integers(often, often + 180))
    shape = float(rng.uniform(0.7, 3.0))
    scale = long / float(rng.uniform(1, most)) ** (1 / shape)
    restores = kind in ("younger", "to an age")
    hours = rng.random() < 0.5 and restores
    # (One restored from an age is refused: what it has had since it was
    # renewed is not known.)
    age = scale * float(rng.uniform(0, 0.5)) * (not restores)
    price, each = (float(x) for x in rng.integers(1, 5000, 2))
    first = int(rng.integers(0, gap))
    services = list(range(first, long, gap))
    life = surv.Weibull.from_params([scale, shape])
    usage = UsageForecast.calendar(START, START + timedelta(long))
    ran = np.arange(long + 1.0)  # by the start of each day
    if hours:
        # On shifts of eight hours on weekdays, whose hours the life counts.
        usage = DutyPlan(Shifts("Mon-Fri", "08:00", "16:00")).forecast(
            START, START + timedelta(long)
        )
        weekday = np.array(
            [(START + timedelta(day)).weekday() < 5 for day in range(long)]
        )
        ran = np.r_[0.0, np.cumsum(weekday / 3)]
        ran *= long / ran[-1]
        life = surv.Weibull.from_params(
            [scale * 8 * weekday.sum() / long, shape]
        )

    def failures(marks, worse=lambda age, since: 1.0, leaves=None):
        """Those expected, the hazard ``worse`` by the unit's age and how long
        it is since the last of its ``marks``."""
        found, now = 0.0, age
        edges = [0, *marks, long]
        for k, (low, high) in enumerate(zip(edges, edges[1:])):
            if k and leaves is not None:
                now = leaves(k, now)
            more = ran[high] - ran[low]
            found += integral(
                lambda x: (
                    worse(k, x)
                    * (shape / scale)
                    * ((now + x) / scale) ** (shape - 1)
                ),
                0.0,
                more,
                lasts,
            )
            now += more
        return found

    lasts, by = float(rng.integers(5, 2 * gap)), float(rng.uniform(0.3, 1.5))
    model = on_condition(scale, shape, by)
    if kind == "younger":
        q, many = float(rng.uniform(0, 0.9)), int(rng.integers(2, 6))
        renews = first > 0 and rng.random() < 0.5
        effect = Restoration(
            q=q,
            replace_every=many if renews else None,
            replacement_cost=0.0 if renews else None,
        )
        right = failures(
            services,
            leaves=lambda k, v: 0.0 if renews and k % many == 0 else q * v,
        )
        alone = failures([])
    elif kind == "to an age":
        to_age = scale * float(rng.uniform(0.01, 0.6))
        ratio = 1.0 if not hours else 8 * weekday.sum() / long
        effect = Restoration(to_age=to_age * ratio)
        right = failures(services, leaves=lambda k, v: to_age)
        alone = failures([])
    elif kind == "for a while":
        effect = Condition(model, fresh=[0.0], stale=[1.0], lasts=lasts)

        def fresh(k, x):
            return np.where((k > 0) & (x < lasts), 1.0, math.exp(by))

        right, alone = failures(services, fresh), failures([], fresh)
    else:
        rate, since = 1 / gap, float(rng.uniform(0, gap))
        effect = Condition(
            model, since_service=True, fresh=[0.2], rate=[rate], since=since
        )

        def rising(k, x):
            return np.exp(by * (0.2 + rate * (x + since * (k == 0))))

        right, alone = failures(services, rising), failures([], rising)
    ask = functools.cache(
        lambda: task_value(
            Task(
                "service",
                every=Recurrence.every(gap, "days", START + timedelta(first)),
                cost=each,
            ),
            Services(in_place(life, price), effect),
            usage,
            unit="hours" if hours else "days",
            age=age,
            mc_samples=runs,
            seed=int(rng.integers(1000)),
        )
    )
    for side, number, spent in (
        ("with", right, each * len(services)),
        ("without", alone, 0.0),
    ):
        # (Failures repaired in place come at random, a Poisson number.)
        error = math.sqrt(number / runs)
        for name, value, off in (
            (f"failures_{side}", number, error),
            (f"cost_{side}", spent + price * number, price * error),
        ):
            yield Answer(
                f"task_value {name}, {kind}",
                functools.partial(lambda name: ask().total[name], name),
                value,
                standard_error=off,
            )


@drawn("the hazard run through, from one service to the next")
def a_service_overdue(rng):
    """A unit repaired where it stands, whose hazard is so many times as high
    once its service is overdue, by its last one as the task, or the effect,
    says it: how often it fails, with the services and with none again."""
    for _ in range(6):
        yield from _overdue(rng)


def _overdue(rng):
    long = int(rng.integers(100, 900))
    gap = int(rng.integers(20, min(long, 300)))
    first = int(rng.integers(1, gap))
    shifts, by_use = rng.random() < 0.5, rng.random() < 0.4
    # (A last service some days ago, whose hours are known.)
    ago = int(rng.integers(1, 100))
    ran = np.ones(ago + long)
    plan = DutyPlan(Continuous())
    if shifts:
        plan = DutyPlan(Shifts("Mon-Fri", "08:00", "16:00"))
        dates = [START + timedelta(day - ago) for day in range(ran.size)]
        ran = np.array([(day.weekday() < 5) / 3 for day in dates])
    by = 24 * np.r_[0.0, np.cumsum(ran)]
    done, by = float(by[ago]), by[ago:] - by[ago]
    life = a_quick_life(rng, 24 * long * 10 ** rng.uniform(-1, 1))
    age = done * float(rng.uniform(0.3, 4))
    ratio = float(rng.choice([rng.uniform(1, 10), rng.uniform(0.2, 1)]))
    after = 24 * gap * float(rng.uniform(0.1, 1.5))
    usage, more, told = {}, {}, {}
    every: object = Recurrence.every(gap, "days", START + timedelta(first))
    how = str(rng.choice(["a date", "itself", "never", "nothing"]))
    if how == "itself":
        since = age * float(rng.uniform(0, 1))
        told = {"since": since}
    elif by_use:
        # (Due at midnight, or as the last run before it stops.)
        reads = float(rng.integers(5000, 50_000))
        usage = {"readings": {"hours": reads}}
        every = Usage(float(by[first] + done), "hours")
        since = min(done, age)
        more = {"last_done_reading": reads - done}
        if how == "never":
            every = Usage(
                float(by[first] + done), "hours", first=reads + by[first]
            )
            since, more = age, {}
    elif how == "a date":
        since = min(done, age)
        more = {"last_done": START - timedelta(ago)}
        every = Recurrence.on(
            [START + timedelta(day) for day in range(first, long, gap)]
        )
    else:
        since = 0.0  # (taken as just done)
    marks = [float(by[day]) for day in range(first, long, gap)]
    if by_use and how != "itself":
        each = float(by[first] + done)
        marks = list(np.arange(float(by[first]), by[-1] - 1e-6, each))

    def failures(marks) -> float:
        """Those expected, from the last service and from each of the next."""
        found, edges = 0.0, [0.0, *marks, float(by[-1])]
        for k, (low, high) in enumerate(zip(edges, edges[1:])):
            late = min(max(low + after - (0 if k else since), low), high)
            a, b, c = (run_through(life, age + x) for x in (low, late, high))
            found += b - a + ratio * (c - b)
        return found

    ask = functools.cache(
        lambda: task_value(
            Task("service", every=every, cost=0.0, **more),
            Services(
                in_place(life.model(), 1.0),
                HazardRatio(ratio, overdue_after=after, **told),
            ),
            plan.forecast(START, START + timedelta(long), **usage),
            unit="hours",
            age=age,
        )
    )
    for side, right in ("with", failures(marks)), ("without", failures([])):
        yield Answer(
            f"task_value failures_{side}, overdue",
            functools.partial(
                lambda side: ask().total[f"failures_{side}"], side
            ),
            right,
        )


@drawn(WALKED)
def a_service_of_no_effect(rng):
    """A service said to do nothing to its unit, which it is worth minus its
    price for: in each month, in all, until the unit is retired, or for ever,
    in today's money with prices that rise."""
    rule, is_on, _ = by_date(rng)
    long, price = int(rng.integers(30, 1500)), float(rng.integers(1, 5000))
    discount, rises, net = of_money(rng)
    rate = math.log1p(net) / YEAR
    retires = float(rng.integers(1, long)) + 0.5
    plan = replace(
        in_place(surv.Weibull.from_params([900.0, 2.0]), 1000.0),
        retire_at=retires,
    )
    done = [d for d in range(long) if is_on(d, START + timedelta(d))]
    kept = done
    does = Services()
    if rng.random() < 0.5:
        does, kept = Services(plan), [day for day in done if day <= retires]
    for_ever = does.plan is None and rate * YEAR > 0.03
    ask = functools.cache(
        lambda: task_value(
            Task("service", every=rule, cost=price),
            does,
            UsageForecast.calendar(START, START + timedelta(long)),
            unit="days",
            discount=discount,
            escalation=rises,
            for_ever=for_ever,
        )
    )
    paid = np.zeros(long)
    paid[kept] = price
    worth = -paid * np.exp(-rate * np.arange(long))
    firsts = [d for d in range(1, long) if (START + timedelta(d)).day == 1]
    yield Answer(
        "task_value value, no effect",
        lambda: ask().value,
        np.add.reduceat(worth, [0, *firsts]),
        max(price, 1.0),
    )
    yield Answer(
        "task_value cost_with, no effect",
        lambda: ask().cost_with,
        np.add.reduceat(paid, [0, *firsts]),
        max(price, 1.0),
    )
    if for_ever:
        days = np.arange(int(25 / rate))
        on = [day for day in days if is_on(day, START + timedelta(int(day)))]
        right = price * np.exp(-rate * np.array(on)).sum()
        yield Answer(
            "task_value value_for_ever, no effect",
            lambda: ask().total["value_for_ever"],
            -right,
        )
        yield Answer(
            "task_value eac_for_ever, no effect",
            lambda: ask().eac_for_ever["with_task"],
            right * rate * YEAR,
        )


# -- dates on a model's clock -------------------------------------------------


@drawn("the site's year walked a quarter of an hour at a time (on_site)")
def dates_on_a_model_s_clock(rng):
    """The dates of a rule at a time of day, over a change of the clocks, in
    real time on a diagram's clock (a shutdown's, or a task's), and in what a
    part has run by then."""
    for _ in range(4):
        yield from _on_a_clock(rng)


def _on_a_clock(rng):
    plant = Plant(rng)
    site, days = plant.site, the_days(14)
    rule = a_rule(rng, days)
    offset = days.of(said(0).date())
    first, last = plant.first, plant.first + plant.long
    quarter = int(rng.choice([0, rng.integers(DAY)]))
    on = rule.falls(rule.anchor, offset + first, offset + last + 1) - offset
    at = np.asarray(site.when(on, quarter), float)
    unit, hours = [("hours", 1.0), ("days", 24.0)][rng.integers(2)]
    clock = str(said(0, quarter).time())
    origin = float(site.when(first, 0))
    real = (at - origin) / 4 / hours
    dates = said(first).date(), said(last).date()
    yield Answer(
        "shutdown_spec times",
        lambda: shaped(
            (
                shutdown_spec(
                    rule.given,
                    *dates,
                    duration=1.0,
                    unit=unit,
                    at=clock,
                    time_zone=site.zone,
                )["times"]
                if on.size
                else []
            ),
            on.size,
        ),
        real,
        1.0,
    )
    begin, end = plant.begin, plant.end
    inside = at[(at > begin) & (at <= end)]
    usage = functools.cache(plant.forecast)
    yield Answer(
        "CalendarContext.rule_times",
        lambda many=inside.size: shaped(
            CalendarContext(usage(), unit=unit).rule_times(
                rule.given, at=clock
            ),
            many,
        ),
        (inside - begin) / 4 / hours,
        1.0,
    )
    # What it has run: dates it stands still between are one.
    known = at[(at >= begin) & (at <= end)]
    until = last if at.size and at[-1] <= end else last - 1
    gauge = plant.gauges["hours"]
    ran = np.asarray(gauge.at(known) - gauge.at(begin)) / hours
    ran = ran[np.diff(ran, prepend=-1.0) > 1e-9]
    yield Answer(
        "Opportunity.from_recurrence in running hours",
        lambda: shaped(
            (
                Opportunity.from_recurrence(
                    "shut",
                    rule.given,
                    dates[0],
                    said(until).date(),
                    unit=unit,
                    usage=usage(),
                    at=clock,
                ).dates
                if ran.size
                else []
            ),
            ran.size,
        ),
        ran,
        1.0,
    )
