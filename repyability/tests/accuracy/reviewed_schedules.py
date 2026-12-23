"""What a second independent review found that no problem of the schedules
reaches.

An asset's packages on random duties, each on its own counter or one for all,
with windows, limits and visits moved, walked visit by visit; how each pair of
them would meet; and the search for the best packages where it goes by sets of
them, with what may be asked of it.
"""

import functools
import random
from dataclasses import replace
from datetime import timedelta
from typing import NamedTuple

import numpy as np

from repyability.schedule import (
    PackageTask,
    Recurrence,
    Strategy,
    best_packages,
)
from repyability.tests import test_schedule_walked as by_minute
from repyability.tests import test_schedule_walked_packages as by_visit
from repyability.tests.accuracy.by_day import every_way, walked
from repyability.tests.accuracy.calendar import NUMBER, shaped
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
