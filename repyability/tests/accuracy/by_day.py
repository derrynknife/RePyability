"""Tasks on the calendar walked a day at a time, by the guide's words, with
nothing of RePyability's. Days are whole numbers, the first of them 0.

An asset's packages (``walked``): one falls due so many days after its last
visit, and is done on that day or, where it joins others, with the nearest
visit of theirs in its window (the earlier of two as near), though never on
or before the day of its last. All there is to do on one day is one stop: one
call-out, the dearest, and the work of each task.

What a task prevents (``serviced``, ``inspected``): a day's failures cost
what they do in the middle of it.
"""

import math
from dataclasses import dataclass
from itertools import combinations, product
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Round:
    """A package: ``every`` so many days from its ``first`` visit, a visit
    costing ``cost`` and taking ``hours`` out of use before its tasks."""

    name: str
    every: int
    first: int = 0
    cost: float = 0.0
    hours: float = 0.0
    early: int = 0
    late: int = 0
    joins: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Job:
    """A task, on its package's visit ``first`` and every ``nth`` after.
    Where it has a life, ``loses(gap)`` is what its failures cost over so
    many days since it was last done (or since the period started), new at
    the first of them, and ``fails(gap)`` how many there are, each of ``lost``
    hours out of use."""

    name: str
    cost: float = 0.0
    hours: float = 0.0
    nth: int = 1
    first: int = 1
    loses: Optional[Callable[[int], float]] = None
    fails: Optional[Callable[[int], float]] = None
    lost: float = 0.0


class Walked(NamedTuple):
    """A strategy over its period: what it costs, the hours out of use, the
    days there is a stop, and the days each task is done on."""

    cost: float
    hours: float
    stops: List[int]
    done: Dict[str, List[int]]

    def meet(self, names) -> bool:
        """Whether two of the tasks named are ever done on one day."""
        return any(
            set(self.done[a]) & set(self.done[b])
            for a, b in combinations(names, 2)
        )


def visit_days(rounds: List[Round], days: int) -> Dict[str, List[int]]:
    """Each package's visits, those of ``days`` days and some past them.
    (Those a package joins come before it in the list.)"""
    found: Dict[str, List[int]] = {}
    furthest = max(one.early + one.late for one in rounds)
    for left, one in zip(range(len(rounds), 0, -1), rounds):
        others = {
            day for name in one.joins if name in found for day in found[name]
        }
        last, due, visits = -1, one.first, []
        while due < days + left * furthest:
            on = due
            # The nearest is looked at last, and the earlier after the later
            # of two as near.
            for away in range(max(one.early, one.late), -1, -1):
                if away <= one.late and due + away in others:
                    on = due + away
                if away <= one.early and last < due - away in others:
                    on = due - away
            visits.append(on)
            last, due = on, on + one.every
        found[one.name] = visits
    return found


def walked(
    rounds: List[Round],
    jobs: List[Job],
    places: Dict[str, str],
    days: int,
    together: Callable = max,
) -> Walked:
    """The strategy with each job in the package ``places`` names, those
    that have one held, over ``days`` days. ``together`` puts together the
    hours of the tasks at a visit, and those of the visits at a stop."""
    held = [r for r in rounds if r.name in places.values()]
    visits = visit_days(held, days)
    cost, hours, stops = 0.0, 0.0, []
    done: Dict[str, List[int]] = {job.name: [] for job in jobs}
    for day in range(days):
        here = [r for r in held if day in visits[r.name]]
        if not here:
            continue
        stops.append(day)
        cost += max(r.cost for r in here)
        out = []
        for r in here:
            number = visits[r.name].index(day) + 1
            work = [
                job
                for job in jobs
                if places[job.name] == r.name
                and number >= job.first
                and (number - job.first) % job.nth == 0
            ]
            cost += sum(job.cost for job in work)
            out.append(r.hours + together([0.0] + [j.hours for j in work]))
            for job in work:
                done[job.name].append(day)
        hours += together(out)
    for job in jobs:
        edges = [0, *done[job.name], days]
        gaps = [b - a for a, b in zip(edges, edges[1:])]
        if job.loses is not None:
            cost += sum(job.loses(gap) for gap in gaps)
        if job.fails is not None:
            hours += job.lost * sum(job.fails(gap) for gap in gaps)
    return Walked(cost, hours, stops, done)


def every_way(
    jobs: List[Job], may: Dict[str, Tuple[str, ...]]
) -> Iterator[Dict[str, str]]:
    """Every way to put the jobs in the packages each ``may`` go in."""
    for names in product(*(may[job.name] for job in jobs)):
        yield {job.name: name for job, name in zip(jobs, names)}


def serviced(hazard, keeps, days, due, age=0.0) -> np.ndarray:
    """The failures expected on each of so many ``days``, of a unit repaired
    where it stands: its cumulative ``hazard`` over the day it ages by. A
    service, on a day of ``due``, leaves it ``keeps`` of its age."""
    found, past = np.empty(days), hazard(age)
    for day in range(days):
        if day in due:
            age *= keeps
            past = hazard(age)
        age += 1.0
        now = hazard(age)
        found[day], past = now - past, now
    return found


def inspected(rate, warns, finds, days, due) -> Tuple[np.ndarray, np.ndarray]:
    """The failures expected on each of so many ``days``, and the parts found
    about to fail, of a part whose life is exponential at ``rate`` a day and
    which shows for ``warns`` days that it will fail. An inspection, on a day
    of ``due``, ``finds`` that with the chance given, and a new part is put
    in, as it is at a failure.

    A part in service will fail within the days it warns, on a day already
    set (``soon``), or is clear of failing for some days more (``clear``) and
    after them as likely to as a new one."""
    soon, clear = np.zeros(warns), np.zeros(warns + 1)
    clear[0] = 1.0
    failures, found = np.zeros(days), np.zeros(days)
    # The chance that a part clear for r more days fails on each day after,
    # and that it does not while an inspection would tell.
    later = np.subtract.outer(np.arange(warns), np.arange(warns + 1))
    fails = np.where(
        later >= 0, np.exp(-rate * later) * -math.expm1(-rate), 0.0
    )
    lasts = np.exp(-rate * (warns - np.arange(warns + 1)))
    for day in range(days):
        if day in due:
            soon += fails @ clear
            left = clear @ lasts
            found[day] = finds * soon.sum()
            soon *= 1.0 - finds
            clear[:] = 0.0
            clear[0], clear[warns] = found[day], left
        # One set to fail today is new from, on average, the middle of it.
        failures[day] = rate * clear[0] + soon[0] * (1.0 + 0.5 * rate)
        clear[0] += clear[1] + soon[0]
        clear[1:-1], clear[-1] = clear[2:].copy(), 0.0
        soon[:-1], soon[-1] = soon[1:].copy(), 0.0
    return failures, found
