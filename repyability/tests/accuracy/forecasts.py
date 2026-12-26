"""Failures and their costs on the calendar: in each month of a year and
in today's money, of a part run to failure, replaced, inspected, tested or
serviced on dates, on a plant that stands at times; and what such a task is
worth.

What the plant has run by any moment, and when each task is done, are
walked on the calendar (``on_site``, ``by_rule``). On that clock the part
is followed through all the units put in (``tended``), and each failure is
worth what the days it can fall on are.
"""

import dataclasses
import functools
import math
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import surpyval as surv
from scipy import special, stats
from scipy.interpolate import PchipInterpolator

from repyability import NonRepairable
from repyability.maintenance import (
    ImperfectRepair,
    Opportunities,
    Opportunity,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.schedule import (
    DutyPlan,
    HazardRatio,
    Inspects,
    Recurrence,
    Replaces,
    Services,
    Shifts,
    Task,
    Usage,
    UsageForecast,
    failures_by_period,
    task_value,
)
from repyability.tests.accuracy import shared
from repyability.tests.accuracy.calendar import (
    PERIODS,
    UNITS,
    YEAR,
    Job,
    Plant,
    a_year,
    of_money,
    some_shifts,
    the_days,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.lives import (
    SPREADS,
    Life,
    Replaced,
    a_life,
    drawn_again,
    halved,
    of_spread,
    on_dates,
)
from repyability.tests.accuracy.on_site import (
    BEFORE,
    DAY,
    day_of,
    period_starts,
    said,
)
from repyability.tests.accuracy.repairable import a_life as staged_life
from repyability.tests.accuracy.schedules import a_device, a_plan, costs, finds
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Stages
from repyability.tests.accuracy.tended import (
    Service,
    Tended,
    edges,
    finer,
    places,
)

FOLLOWED = "every unit put in followed on the plant's clock (tended)"
#: The first day of ``on_site``'s walk, counted as ``by_rule`` does.
SINCE = 365
#: Its first Monday.
MONDAY = 3


class Clock:
    """What a part has run since a forecast's start, in its own ``unit``, at
    every quarter of an hour of it, and what money is worth then, in today's,
    at the continuous ``rate`` a year."""

    def __init__(self, plant: Plant, unit: str, rate: float):
        meter, scale = UNITS[unit]
        self.plant, self.meter, self.scale = plant, meter, scale
        added = plant.working.added[meter][plant.begin : plant.end] / scale
        self.added, self.quarters = added, np.arange(added.size + 1)
        self.ran = np.r_[0.0, np.cumsum(added)]
        self.rate = rate / (DAY * YEAR)  # a quarter of an hour
        # (A start comes as its quarter does, and hours all through it.)
        self.into = 0.0 if meter == "starts" else 0.5
        middle = np.exp(-self.rate * (self.quarters[:-1] + self.into))
        self.paid = np.r_[0.0, np.cumsum(added * middle)]
        self.runs = np.flatnonzero(added > 0)

    @property
    def total(self) -> float:
        return float(self.ran[-1])

    def at(self, real):
        """What it has run at a real quarter of an hour of the walk."""
        return np.interp(
            np.asarray(real) - self.plant.begin, self.quarters, self.ran
        )

    def exactly(self, real: int) -> float:
        """What it has run by a whole quarter, to the last digit."""
        return math.fsum(self.added[: real - self.plant.begin])

    def first(self, ran: np.ndarray) -> np.ndarray:
        """The first real quarter at which it has run so much, whichever
        side of that its running total rounds to (``inf`` for never)."""
        ran, near = np.asarray(ran, float), 1e-9 * self.total
        k = np.searchsorted(self.ran, ran - near)
        k = np.clip(k, 1, self.quarters.size - 1)
        quarter = self.ran[k] - self.ran[k - 1]
        into = (ran - self.ran[k - 1]) / np.where(quarter > 0.0, quarter, 1.0)
        # (As a quarter ends, if only rounding tells it from that.)
        into = np.where(self.ran[k] - ran <= near, 1.0, into)
        into = np.clip(into, 0.0, 1.0) if self.into else 0.0
        at = self.plant.begin + k - 1 + into
        return np.where(ran > self.total + near, np.inf, at)

    def worth_at(self, real):
        return np.exp(-self.rate * (np.asarray(real) - self.plant.begin))

    def worth(self, at: np.ndarray) -> np.ndarray:
        """What money is worth, on average, over the time it runs from each
        of ``at`` to the next."""
        paid = np.interp(at, self.ran, self.paid)
        return np.diff(paid) / np.diff(at)

    def worth_then(self, at: np.ndarray) -> np.ndarray:
        """What it is worth as it has run so much, in the middle of a run."""
        k = np.searchsorted(self.ran, at, "right") - 1
        k = np.minimum(k, self.quarters.size - 2)
        into = (at - self.ran[k]) / (self.ran[k + 1] - self.ran[k])
        into = np.clip(into, 0.0, 1.0) if self.into else 0.0
        return np.exp(-self.rate * (k + into))


class Asked:
    """A forecast's periods, as a user asks for them: the real quarters of
    an hour at which each ends."""

    def __init__(self, rng, plant: Plant):
        names = [p for p in PERIODS if p != "day" or plant.long < 60]
        self.period = str(rng.choice(names))
        self.year_start = int(rng.integers(1, 13)) if rng.random() < 0.2 else 1
        starts = period_starts(self.period, self.year_start)
        starts = plant.site.when(np.array(starts))
        inside = starts[(starts > plant.begin) & (starts < plant.end)]
        self.ends = np.r_[inside, plant.end]

    def of(self, real) -> np.ndarray:
        """The period each of some moments is in."""
        return np.searchsorted(self.ends, np.asarray(real), "right")


def done_by_date(rng, plant: Plant, meter: str):
    """A task by the calendar, when it is done, as each of its days, or its
    visits', starts, or as the forecast does, and what a ``meter`` has run
    from its last date to the start (None if it says none, or one before the
    walk)."""
    days = the_days(14)
    start = plant.first + SINCE
    end = start + plant.long - (plant.stop[1] == 0)
    while True:
        job = Job(rng, days, "the task", least=10)
        if not job.weekends and days.weekday[start] > 4:
            continue
        if job.last is not None and job.last > end:
            continue
        found = np.array([each[1] for each in job.walked(start, end)], int)
        if found.size <= 40:
            break
    real = plant.site.when(found - SINCE) if found.size else np.zeros(0)
    real = np.maximum(real, plant.begin).astype(float)
    task = dataclasses.replace(job.task, cost=None, duration=None)
    ran = 0.0 if job.last is None else None
    if job.last is not None and job.last > SINCE - 38:
        last = plant.site.when(job.last - SINCE)
        gauge = plant.gauges[meter]
        ran = max(float(gauge.at(plant.begin) - gauge.at(last)), 0.0)
    return task, real[real < plant.end], ran


def as_a_run_stops(rng, plant: Plant, meter: str) -> float:
    """An amount of a ``meter`` that comes round, one time or time after
    time, as a run stops: what it runs from the start of the forecast to one
    of the stops, or a whole part of that, to its last digit (a little less
    would be due before the stop)."""
    stops = plant.stops()
    stops = stops[(stops > plant.begin) & (stops <= plant.end)]
    stops, gauge = np.r_[stops, plant.end], plant.gauges[meter]
    ran = gauge.at(stops) - gauge.at(plant.begin)
    most = gauge.ran(plant.begin, int(rng.choice(stops[ran > 0])))
    parts = np.arange(1, 16)
    # (Whole parts of a run's hours where there are such.)
    whole = parts[np.isclose(most / parts, np.round(most / parts, 1))]
    every = most / int(rng.choice(whole if whole.size else parts))
    short = round(every, 1)  # (As one would write it.)
    return short if math.isclose(every, short, rel_tol=1e-12) else every


def done_by_use(rng, plant: Plant, meter: str):
    """A task every so much of a ``meter``, when it is done, as it gets there
    or at the next visit of a crew, counted on from what it then reads, and
    what it has run since the last at the start."""
    gauge, site = plant.gauges[meter], plant.site
    begun, ended = gauge.at([plant.begin, plant.end])
    every = float(ended - begun) / float(rng.uniform(0.7, 15))
    last = max(float(begun) - every * float(rng.uniform(0, 1.6)), 0.0)
    if meter == "starts":
        every = max(math.ceil(every / plant.share) * plant.share, plant.share)
    elif rng.random() < 0.6:
        every, last = as_a_run_stops(rng, plant, meter), float(begun)
    visits, first, gap = None, 0, int(rng.integers(1, 15))
    if rng.random() < 0.4:
        first = plant.first - int(rng.integers(0, 15))
        day = the_days(14).date(first + SINCE)
        visits = Recurrence.every(gap, "days", day)
    task = Task(
        "the task",
        every=Usage(every, meter),
        last_done_reading=last,
        visits=visits,
    )
    found: List[float] = []
    due = last + every
    while True:
        # (Overdue at the start, it is done then.)
        at = gauge.reaches(due) if due > begun else float(plant.begin)
        if at < plant.end and visits is not None and due > begun:
            day = int(site.clock[int(at)] // DAY - BEFORE)
            wait = (first - day) % gap
            at = float(site.when(day + wait)) if wait else at
        if abs(at - plant.end) < 1e-6:
            # (Rounding alone says which side of the end that is: another.)
            return done_by_use(rng, plant, meter)
        if at > plant.end:
            return task, np.array(found), float(begun) - last
        found.append(at)
        due = float(gauge.at(at)) + every


class Tasked:
    """A plant, a part on its clock, what a task does to it on its dates
    (``"replaced"``, ``"inspected"`` for a warning, ``"serviced"``, or
    ``"run to failure"``, with no task), its prices and what is asked. One
    ``"changed"`` is replaced every so much that it runs, with no task."""

    def __init__(self, rng, kind: str, most: float = 8.0, days=(30, 350)):
        self.named, self.kind = kind, "replaced" if kind == "changed" else kind
        while True:
            self.plant = plant = Plant(rng, days=days)
            units = [u for u, (m, _) in UNITS.items() if m in plant.gauges]
            self.unit = str(rng.choice(units))
            if "starts" in units and rng.random() < 0.2:
                self.unit = "starts"
            self.discount, self.rises, self.net = of_money(rng)
            rate = float(np.log1p(self.net))
            self.clock = clock = Clock(plant, self.unit, rate)
            if clock.total * clock.scale > (
                3 if self.unit == "starts" else 20
            ):
                break
        self.asked = Asked(rng, plant)
        self.in_place = kind == "serviced" and rng.random() < 0.5
        lives = np.exp(rng.uniform(np.log(0.05), np.log(most)))
        self.life = a_life(rng, clock.total / float(lives))
        self.age = 0.0
        if rng.random() < 0.6:
            self.age = self.life.mean * float(rng.uniform(0.01, 1.5))
            while self.life.lasts(self.age) < 1e-3:
                self.age /= 2
        self.failure = float(rng.integers(100, 100_000))
        ratio = float(np.exp(rng.uniform(np.log(1e-3), np.log(0.99))))
        self.change = self.failure * ratio
        self.years = (plant.end - plant.begin) / (DAY * YEAR)
        self.usage = functools.cache(plant.forecast)
        self.task: Optional[Task] = None
        self.policy: Dict = {}
        self.done = self.ran = np.zeros(0)
        if kind == "changed":
            self.done, self.ran = self.every_so_much(rng)
        elif kind != "run to failure":
            draw = done_by_date if rng.random() < 0.6 else done_by_use
            self.task, self.done, last = draw(rng, plant, clock.meter)
            self.ran = clock.at(self.done)
        self.warns, self.finds, self.does = 0.0, 1.0, None
        if kind == "inspected":
            low = float(rng.uniform(np.log(0.01), 0.0))
            self.warns = self.life.mean * float(np.exp(low))
            self.finds = float(rng.choice([1.0, rng.uniform(0.2, 1.0)]))
        if kind == "serviced":
            self.effect, does = self.an_effect(rng, last)
            self.does = dataclasses.replace(does, in_place=self.in_place)

    def an_interval(self, rng) -> float:
        """So much that it runs, or one that comes round as a run stops."""
        clock = self.clock
        if clock.meter != "starts" and rng.random() < 0.6:
            return as_a_run_stops(rng, self.plant, clock.meter) / clock.scale
        every = clock.total / float(rng.uniform(0.7, 15))
        if clock.meter == "starts":
            every = max(round(every / self.plant.share), 1) * self.plant.share
        return every

    def every_so_much(self, rng):
        """When it is changed, by the calendar and by its clock."""
        every, since = self.an_interval(rng), 0.0
        if rng.random() < 0.5:
            since = every * float(rng.uniform())
        return self.changed(every, since)

    def changed(self, every: float, since: float):
        """When it is, ``every`` so much that it runs, the last ``since``."""
        self.policy = {"every": every, "resets": False, "since_renewal": since}
        ran = np.arange(1, self.clock.total / every + 2) * every - since
        when = self.clock.first(ran)
        inside = when < self.plant.end
        return when[inside], ran[inside]

    def an_effect(self, rng, last: Optional[float]):
        """What a service does, as a user says it and as ``tended`` does; the
        ``last`` was done when its meter read so much less than now."""
        mean, keeps = self.life.mean, float(rng.uniform(0.01, 1.2))
        kinds = ["kijima2", "to an age", "a hazard ratio"]
        kind = str(rng.choice(kinds + ["kijima1"] * (not self.in_place)))
        if kind == "to an age":
            to_age = mean * float(rng.uniform(0.01, 0.6))
            return Restoration(to_age=to_age), Service(to_age=to_age)
        if kind != "a hazard ratio":
            # (None has been done since it was new.)
            does = Service(keeps, kind == "kijima1", since=self.age)
            return Restoration(q=keeps, model=kind), does
        ratio = float(rng.choice([rng.uniform(1, 10), rng.uniform(0.2, 1)]))
        late = mean * float(np.exp(rng.uniform(np.log(0.02), 0.0)))
        since: Optional[float] = self.age * float(rng.uniform())
        ran = since
        if last is not None and rng.random() < 0.6:
            since, ran = None, min(last / self.clock.scale, self.age)
        return (
            HazardRatio(ratio, overdue_after=late, since=since),
            Service(ratio=ratio, late=late, since=ran),
        )

    # -- asked of the package --------------------------------------------

    def what(self, priced: bool = True):
        """The part, with what the task does to it."""
        model = self.life.model()
        if self.kind == "serviced":
            repair, replace = self.failure * 0.4, self.failure * 0.6
            if self.in_place:
                repair, replace = self.failure, None
            plan = UnitPlan(
                model,
                "instant",
                prices=Prices(repair=repair, replace=replace),
                imperfect_repair=(
                    ImperfectRepair(q=1.0) if self.in_place else None
                ),
            )
            return Services(plan, self.effect)
        part = NonRepairable(model, unplanned_cost=self.failure)
        if self.policy:
            part = NonRepairable(
                model, planned_cost=self.change, unplanned_cost=self.failure
            )
        elif self.kind == "replaced":
            return Replaces(part)
        if self.kind == "inspected":
            return Inspects(
                part,
                pf_interval=self.warns,
                detection_probability=self.finds,
                found_cost=self.change,
            )
        return part

    def by_period(self, **more):
        """Its failures by period."""
        task = self.task
        if task and self.kind == "replaced":
            task = dataclasses.replace(task, cost=self.change)
        return failures_by_period(
            self.what(),
            self.usage(),
            self.asked.period,
            year_start=self.asked.year_start,
            unit=self.unit,
            age=self.age,
            discount=self.discount,
            escalation=self.rises,
            **({"task": task} if task else self.policy),
            **more,
        )

    def worth(self, price: float, **more):
        """What the task is worth at a ``price`` each time."""
        return task_value(
            dataclasses.replace(self.task, cost=price),
            self.what(),
            self.usage(),
            age=self.age,
            unit=self.unit,
            discount=self.discount,
            escalation=self.rises,
            period=self.asked.period,
            year_start=self.asked.year_start,
            **more,
        )

    # -- the right answers -----------------------------------------------

    @property
    def ends(self) -> np.ndarray:
        """What the part has run by each period's end."""
        return self.clock.at(self.asked.ends)

    def cells(self) -> np.ndarray:
        """Edges to follow it on, with every time that matters: closer
        together after one from which units put in may start to fail, if they
        fail fastest then."""
        life, total = self.life, self.clock.total
        step = min(total / 40, life.mean * min(life.spread, 1.0) / 2)
        marks = [self.ends, self.ran]
        begins = np.r_[-self.age, self.ran] + life.offset
        begins = begins[(begins >= 0) & (begins < total)]
        if life.offset:
            marks.append(begins)
        if life.spread > 1:
            marks += [begins + step / 4**k for k in (1, 2, 3)]
        if self.kind == "inspected":
            marks.append(self.ran + self.warns)
        if self.does and self.does.ratio != 1.0:
            late = np.r_[-self.does.since, self.ran] + self.does.late
            marks.append(late[(late > 0) & (late < total)])
        until = max(total, float(np.concatenate(marks).max()))
        return edges(np.concatenate(marks), until, step)

    def tended(self, at: np.ndarray, tasked: bool = True) -> Tended:
        """The part, followed on cells with edges ``at``, the task done or
        (not ``tasked``) never again."""
        when = {}
        if self.ran.size and tasked:
            when[self.kind] = places(at, self.ran)
        return Tended(
            self.life,
            self.age,
            at,
            warns=self.warns,
            finds=self.finds,
            does=self.does,
            **when,
        )

    def expected(self, tasked: bool = True) -> Tuple[np.ndarray, ...]:
        """The expected failures and planned replacements in each period, the
        same in today's money at a price of 1, and the chance of no failure
        by each period's end, with the task done or never again."""
        at, done = self.cells(), self.done[: None if tasked else 0]
        clock, asked = self.clock, self.asked
        periods = asked.ends.size

        def work(times: int) -> np.ndarray:
            fine = finer(at, times)
            stop = int(places(fine, [clock.total])[0])
            unit = self.tended(fine, tasked)
            if self.in_place:
                found = unit.in_place(stop)
            else:
                # (And what an inspection finds after the clock's last hour.)
                past = min(stop + (self.kind == "inspected"), fine.size - 1)
                found = unit.followed(0, past, (1, 0))
                found = dataclasses.replace(found, fails=found.fails[:stop])
            # (A cell after a period in which nothing ran is the next's.)
            low = fine[:stop]
            here = np.searchsorted(self.ends, low + 1e-9 * clock.total)
            money = found.fails * clock.worth(fine[: stop + 1])
            rows = [
                np.bincount(here, x, periods)[:periods]
                for x in (found.fails, money)
            ]
            planned = np.zeros(done.size)
            when = np.zeros(0, int)
            if done.size:
                when = asked.of(done)
                at_ = places(fine, self.ran)
                inside = at_ < stop + (self.kind == "inspected")
                planned[inside] = found.planned[at_[inside]]
                planned[~inside] = float(self.kind == "replaced")
                if self.kind == "inspected":
                    # The first of those between which nothing runs.
                    planned[1:][np.diff(at_) == 0] = 0.0
            worth = clock.worth_at(done)
            # Those put in fail there and then if they are dead on arrival.
            dead = unit.dead if self.in_place else unit.dead / (1 - unit.dead)
            for row, each in zip(rows, (planned, planned * worth)):
                row += dead * np.bincount(when, each, periods)[:periods]
                row[0] += 0.0 if self.age else dead
            for x in (planned, planned * worth):
                rows.append(np.bincount(when, x, periods)[:periods])
            rows.append(
                self.none_by(found, places(fine, self.ends), unit.dead)
            )
            return np.array(rows)

        return tuple(halved(work, 1, agree=5e-5, most=7, small=1e-9))

    def none_by(self, found, ends: np.ndarray, dead: float) -> np.ndarray:
        """The chance of no failure by each period's end, what is done in it
        as its clock stops done too."""
        if self.task is None:
            return found.none[ends]  # (What falls due then is the next's.)
        periods = self.asked.ends.size
        when = self.asked.of(self.done)
        dates = np.cumsum(np.bincount(when, minlength=periods)[:periods])
        met = np.array(
            [
                np.unique(self.ran[self.ran < e * (1 - 1e-12)]).size
                for e in self.ends
            ]
        )
        if self.kind == "replaced":
            # (Each date puts one in, those between which nothing runs too.)
            return found.none[ends] * (1 - dead) ** (dates - met)
        stops = np.isclose(self.ran[:, None], self.ends, rtol=1e-12, atol=0)
        late = np.any(stops & (when[:, None] <= np.arange(periods)), axis=0)
        return np.where(late, found.then[ends], found.none[ends])

    def counted(self, first: int, last: int, most) -> np.ndarray:
        """The chance of each number of failures (rows), and of parts
        replaced as an inspection finds them (columns), in the periods from
        ``first`` to ``last``; ``most`` of each stands for more too."""
        at, ends = self.cells(), np.r_[0.0, self.ends]
        # Each counts in the period of the first date it can be on.
        ran, once = np.unique(self.ran, return_index=True)
        when = self.asked.of(self.done)[once]
        ran = ran[(when >= first) & (when <= last)]

        def work(times: int) -> np.ndarray:
            fine = finer(at, times)
            begin, stop = places(fine, [ends[first], ends[last + 1]])
            dated = set(places(fine, ran)) if ran.size else set()
            unit = self.tended(fine)
            return unit.followed(begin, stop, most, dated).counts

        return halved(work, 1, agree=5e-5, most=7, small=1e-3)

    def played(self, rng, runs: int) -> np.ndarray:
        """What each of so many units, played by chance, costs in each
        period, in today's money (rows by run)."""
        clock, periods = self.clock, self.asked.ends.size
        total = np.zeros((runs, periods + 1))
        at = self.cells()
        at = at[at <= clock.total * (1 + 1e-12)]
        (run, time), dead, planned = self.tended(at).played(rng, runs)
        when = np.searchsorted(self.ends, time + 1e-9 * clock.total)
        inside = when < periods
        run, time, when = run[inside], time[inside], when[inside]
        np.add.at(total, (run, when), self.failure * clock.worth_then(time))
        new = dead[1] == 0  # (at the start)
        np.add.at(total[:, 0], dead[0][new], self.failure)
        worth, when = clock.worth_at(self.done), self.asked.of(self.done)
        if self.kind == "replaced":
            np.add.at(total.T, when, self.change * worth[:, None])
            planned = (planned[0][:0], planned[1][:0])
        ran, once = np.unique(self.ran, return_index=True)
        for (who, edge), price in (
            ((dead[0][~new], dead[1][~new]), self.failure),
            (planned, self.change),
        ):
            if who.size:
                each = np.searchsorted(ran, at[edge] - 1e-9 * clock.total)
                each = once[each]
                np.add.at(total, (who, when[each]), price * worth[each])
        return total[:, :periods]


class Aged(Tasked):
    """The part changed at an age, whenever it was put in, and as it fails,
    with no task: its renewals are summed on a grid that age is on
    (``lives.Replaced``)."""

    def __init__(self, rng, most: float = 8.0, days=(30, 350)):
        super().__init__(rng, "run to failure", most, days)
        self.named = "changed at an age"
        self.life = dataclasses.replace(self.life, dead=0.0)
        self.every = every = self.an_interval(rng)
        self.policy = {"every": every, "resets": True}
        # The grid's step, of which the age it is changed at is so many.
        self.steps = max(math.ceil(100 * every / self.clock.total), 1)
        step = every / self.steps
        self.cells_ = math.ceil(self.clock.total / step * (1 - 1e-12))
        if self.age:
            ago = min(self.age / step, self.steps * float(rng.uniform(0, 1.3)))
            self.age = max(round(ago), 1) * step
        self.late = self.age > every * (1 - 1e-9)
        self.old = 0.0 if self.late else self.age  # once those late are

    def dated(self) -> Tuple[np.ndarray, ...]:
        """When, and by its clock, it is changed as long as it does not
        fail: one past its age is at once."""
        ran = self.every * np.arange(1, self.clock.total / self.every + 2)
        ran -= self.old
        when = self.clock.first(ran)
        if self.late:
            when, ran = np.r_[self.plant.begin, when], np.r_[0.0, ran]
        inside = when < self.plant.end
        return when[inside], ran[inside]

    def lasting(self, t: np.ndarray) -> np.ndarray:
        """The chance that it has not failed by ``t`` on its clock."""
        whole, rest = np.divmod(t + self.old, self.every)
        lasts = self.life.lasts
        chance = lasts(self.every) ** whole * lasts(rest)
        return chance / lasts(self.old)

    def expected(self, tasked: bool = True) -> Tuple[np.ndarray, ...]:
        clock, ends, periods = self.clock, self.ends, self.ends.size
        when, ran = self.dated()
        chance = self.lasting(ran)
        of, worth = self.asked.of(when), clock.worth_at(when)
        until = self.cells_ * self.every / self.steps
        failed, old = self.life.failed, self.old
        # Of parts put in one after another at that age, those that fail.
        lasts = float(self.life.lasts(self.every))
        one = failed(self.every) * lasts ** np.arange(until // self.every + 3)
        gone = np.r_[0.0, np.cumsum(one)]

        def first(t: np.ndarray) -> np.ndarray:
            """The chance that a part has failed by ``t``: until one does
            each is put in on a known date, so it is worked out at any time,
            on either side of a date just beside it."""
            whole, rest = np.divmod(old + t, self.every)
            by = gone[whole.astype(int)] + lasts**whole * failed(rest)
            return (by - failed(old)) / self.life.lasts(old)

        def after(t: np.ndarray) -> np.ndarray:
            """The changes by ``t`` of the part put in at that failure, and of
            those put in one after another from then."""
            back = t[:, None] - self.every * np.arange(1, one.size)
            by = np.where(back > 0, first(np.maximum(back, 0.0)), 0.0)
            return by @ lasts ** np.arange(1, one.size)

        def work(times: int) -> np.ndarray:
            cells = self.cells_ * times
            grid = np.linspace(0.0, until, cells + 1)
            part = Replaced(self.life, until, cells, self.every, self.old)
            fails = part.failures()
            # (Those changed after a failure come at any time.)
            moved = part.planned(fails, chain=False)
            marks = np.unique(np.r_[grid, ends])
            marks = marks[marks <= clock.total * (1 + 1e-12)]
            here = np.searchsorted(ends, marks[:-1] + 1e-9 * clock.total)
            money, rows = clock.worth(marks), []
            for by, own in (fails, first), (moved, after):
                rest = PchipInterpolator(grid, by - own(grid))
                each = np.diff(rest(marks)) + np.diff(own(marks))
                for x in each, each * money:
                    rows.append(np.bincount(here, x, periods)[:periods])
            return np.array(rows)

        fails, paid, moved, spent = halved(work, 1, 1e-4, 8, 1e-9)
        moved += np.bincount(of, chance, periods)
        spent += np.bincount(of, chance * worth, periods)
        return fails, paid, moved, spent, self.lasting(ends)

    def played(self, rng, runs: int) -> np.ndarray:
        clock, life = self.clock, self.life
        periods, everyone = self.asked.ends.size, np.arange(runs)
        total = np.zeros((runs, periods + 1))
        when, ran = self.dated()
        dates = (
            np.r_[self.asked.of(when), periods],
            np.r_[clock.worth_at(when), 0.0],
        )
        ages = np.r_[0.0, np.geomspace(1e-9, 1e4, 60_000)] * life.mean
        ages = np.unique(np.r_[ages, life.offset + ages])
        with np.errstate(divide="ignore"):
            adds = -np.log(life.lasts(ages))
        rises = np.isfinite(adds) & np.r_[True, np.diff(adds) > 0]
        rises[:-1] |= rises[1:]
        ages, adds = ages[rises], adds[rises]
        # How often each has been changed with no failure (-1: one has).
        at, age = np.zeros(runs), np.full(runs, self.old)
        times = np.zeros(runs, int)
        if self.late:
            total[:, 0] += self.change
            times += 1
        who = everyone
        while who.size:
            left = np.interp(age[who], ages, adds)
            left += rng.exponential(size=who.size)
            fails = np.interp(left, adds, ages)
            fails[left > adds[-1]] = np.inf
            first = fails < self.every
            at[who] += np.minimum(fails, self.every) - age[who]
            age[who] = 0.0
            due = ~first & (times[who] >= 0)
            some, k = who[due], np.minimum(times[who[due]], len(when))
            np.add.at(total, (some, dates[0][k]), self.change * dates[1][k])
            times[some] += 1
            for each, price in (
                (who[first], self.failure),
                (who[~first & ~due], self.change),
            ):
                then = np.searchsorted(self.ends, at[each])
                each, then = each[then < periods], then[then < periods]
                worth = clock.worth_then(at[each])
                np.add.at(total, (each, then), price * worth)
            times[who[first]] = -1
            who = who[at[who] < clock.total * (1 + 1e-9)]
        return total[:, :periods]


class Early(Tasked):
    """A part many of whose lives are short (gamma ones of a shape from 0.11
    to 0.4), changed every so much that it runs, once as its clock comes to
    what it reads at the end of a period: the new part has run nothing by
    then, and what fails in its first moments is the next period's."""

    def __init__(self, rng, most: float = 8.0, days=(30, 350)):
        super().__init__(rng, "changed", most, days)
        self.named = "changed as a period ends"
        end = int(rng.choice(self.asked.ends[self.ends > 0]))
        ran, total = self.clock.exactly(end), self.clock.total
        times = int(rng.integers(1, 2 + int(15 * ran / total)))
        past = float(rng.choice([0.0, rng.uniform()]))  # of an interval
        every = ran / (times - past)
        self.done, self.ran = self.changed(every, past * every)
        # Its mean as the range has it, and at most so many lives in all.
        low = np.log(max(total / most, every / 10))
        high = np.log(min(total * 20, every * 100))
        mean = float(np.exp(rng.uniform(low, high)))
        spread = float(rng.uniform(1.6, SPREADS["gamma"][1]))
        lives = of_spread("gamma", mean, spread)
        self.life = Life(((1.0, "gamma", *lives),))
        self.age = mean * float(rng.choice([0.0, rng.uniform(0.01, 1.5)]))


#: The fields of a forecast, and of what a task is worth, that are amounts of
#: money.
MONEY = {
    *("expected_cost", "expected_npv", "npv", "eac"),
    *("with_task", "without_task", "value"),
    *("task_cost", "cost_with", "cost_without"),
}


def by_fields(asked, name: str, rows, words: str = "", price: float = 1.0):
    """An answer for each of ``rows``, ``(field, right, size)``, of what
    ``asked``, a function or one asked already (``shared.Asked``), gives; a
    field of its ``total`` after a point. An amount of money is a chance of
    ``price``."""
    known = asked if isinstance(asked, shared.Asked) else shared.Asked(asked)

    def of(field: str, value):
        whole, _, key = field.partition(".")
        found = getattr(value, whole)
        return found[key] if key else found

    for field, right, size in rows:
        yield Answer(
            f"{name} {field}{words}",
            known.of(functools.partial(of, field)),
            right,
            size,
            whole=price if field.split(".")[-1] in MONEY else 1.0,
        )


KINDS = ("run to failure", "changed", "replaced", "inspected", "serviced")


def _a_part(rng, early: float = 0.0, **more) -> Tasked:
    """A part of any kind, one of ``Early`` with a chance of ``early``."""
    share = [0.1, 0.1, 0.12, 0.2, 0.2, 0.28 - early, early]
    kind = str(rng.choice(("aged", *KINDS, "early"), p=share))
    others = {"aged": Aged, "early": Early}
    if kind in others:
        return others[kind](rng, **more)
    return Tasked(rng, kind, **more)


@drawn(FOLLOWED)
@drawn_again
def failures_in_each_month(rng):
    """The failures of a part that runs to failure, or is replaced,
    inspected or serviced on dates, in each month (or week, or quarter) of a
    plant that stands at times, with their cost and what it is worth
    today."""
    part = _a_part(rng, early=0.08)
    fails, worth, planned, planned_worth, none = part.expected()
    asked = functools.cache(lambda: part.by_period(mc_samples=20, seed=1))
    cost = part.failure * fails + part.change * planned
    npv = part.failure * worth + part.change * planned_worth
    ran = np.diff(part.ends, prepend=0.0)
    # (One less the chance of none is right to 1e-15 or so, and no closer: a
    # smaller chance's digits are held to by the expected failures.)
    some = 1 - none
    rows = [
        ("operating", ran, part.clock.total),
        ("expected_failures", fails, None),
        ("probability", some, np.maximum(some, 1e-11)),
        ("expected_cost", cost, None),
        ("expected_npv", npv, None),
        ("npv", npv.sum(), None),
        ("eac", a_year(npv.sum(), part.net, part.years), None),
        ("total.expected_failures", fails.sum(), None),
        ("total.expected_cost", cost.sum(), None),
    ]
    if part.policy or part.kind in ("replaced", "inspected"):
        rows.append(("expected_planned", planned, None))
    # (Of its two prices, the lesser.)
    price = min(part.failure, part.change)
    words = f", {part.named}"
    yield from by_fields(asked, "failures_by_period", rows, words, price)


TRANSFORM = "the renewal equation's transform, inverted (mpmath)"


@drawn("each stretch between two stops on its own (lives.on_dates)")
def changed_at_a_site_s_stops(rng):
    """The failures in each week of a part changed for nothing at every one
    of a site's stops, whatever its age, and what they cost."""
    weeks, gap = int(rng.integers(2, 9)), int(rng.integers(3, 25))
    mean = 10 ** float(rng.uniform(0.3, 2))
    life = a_life(rng, mean, wears=True, shares=False)
    life = Life(((1.0, *life.modes[-1][1:]),), float(round(life.offset)))
    price = float(10 ** rng.uniform(0, 5))
    part = NonRepairable(
        life.model(),
        planned_cost=0.0,
        unplanned_cost=price,
        opportunity_cost=0.0,
    )
    start = date(2027, 1, 4)
    asked = functools.cache(
        lambda: failures_by_period(
            part,
            UsageForecast.calendar(
                str(start), str(start + timedelta(7 * weeks))
            ),
            "week",
            unit="days",
            calendar=part.optimal_opportunity_policy(
                Opportunities(
                    [Opportunity("stop", period=float(gap))], any_day=False
                )
            ),
        )
    )
    stops = [float(k * gap) for k in range(1, 7 * weeks // gap + 1)]
    fails = []
    for week in range(weeks):
        table = on_dates(life, stops, 7.0 * week, 7.0 * week + 7, unit=1.0)
        fails.append(float(np.arange(len(table)) @ table.sum(axis=1)))
    fails = np.array(fails)
    size = np.maximum(fails, 1e-9)
    rows = [
        ("expected_failures", fails, size),
        ("expected_cost", price * fails, price * size),
        ("total.expected_failures", fails.sum(), size.sum()),
    ]
    yield from by_fields(asked, "failures_by_period", rows, ", at stops")


def renewed(lives, x: float) -> float:
    """The failures by ``x`` of a part put in new at 0, and replaced by a new
    one at once as it fails, whose life is one of some gamma ``lives``,
    ``(share, shape, rate)``."""

    def transform(s):
        by = mpmath.fsum(p * (1 + s / rate) ** -k for p, k, rate in lives)
        return by / (s * (1 - by))

    if x == 0.0:
        return 0.0
    with mpmath.workdps(25):
        found = mpmath.invertlaplace(transform, x, method="talbot")
        return float(found)


def lasting(lives, x: float) -> float:
    """The chance that such a part has not failed by ``x``."""
    return math.fsum(
        p * special.gammaincc(k, rate * x) for p, k, rate in lives
    )


@problem(TRANSFORM)
def a_change_as_a_month_s_last_shift_ends():
    """The failures in each month of a part many of whose lives are short, on
    shifts from 08:00 to 16:00 every day, changed every 248 h: the first
    change falls due as the last shift of January ends, and the new part runs
    nothing until February."""
    lives, every = ((1.0, 0.2, 0.2 / 500),), 31 * 8.0
    # (In March the second part runs its last 24 h and the third its first
    # 224 h: together what one does from new until it is changed.)
    whole, short = renewed(lives, every), renewed(lives, 28 * 8.0)
    fails, changed = np.array([whole, short, whole]), np.array([1.0, 0.0, 1.0])
    lasts = lasting(lives, every), lasting(lives, 28 * 8.0)
    none = lasts[0] * np.array([1.0, lasts[1], lasts[0] * lasts[1]])
    model = surv.Gamma.from_params([0.2, 0.2 / 500])
    part = NonRepairable(model, planned_cost=100, unplanned_cost=1000)
    asked = functools.cache(
        lambda: failures_by_period(
            part,
            DutyPlan(Shifts("Mon-Sun", "08:00", "16:00")).forecast(
                "2027-01-01", "2027-04-01"
            ),
            "month",
            unit="hours",
            every=every,
            resets=False,
            mc_samples=20,
            seed=1,
        )
    )
    rows = [
        ("expected_failures", fails, None),
        ("expected_planned", changed, None),
        ("expected_cost", 1000 * fails + 100 * changed, None),
        ("probability", 1 - none, None),
        ("total.expected_failures", fails.sum(), None),
    ]
    yield from by_fields(asked, "failures_by_period", rows, ", changed")


@problem(TRANSFORM)
def a_change_at_a_month_s_last_start():
    """The failures in each month, and what they are worth today, of a part
    counted in starts, some of whose lives are short, on a plant that runs
    four in five of its shifts on Thursdays and Saturdays, changed every 12.8
    starts: the first change falls due at the sixteenth, the last of April,
    and the new part makes none until May."""
    lives = (0.42, 2.23, 0.0115), (0.58, 0.124, 0.000294)
    failure, change, share, often = 15_000, 120, 0.8, 16
    first, last = date(2027, 3, 5), date(2027, 8, 19)
    days = np.arange((last - first).days)
    days = days[np.isin((days + first.weekday()) % 7, (3, 5))]
    month = np.array([(first + timedelta(int(d))).month - 3 for d in days])
    # By each start, its own counted: those of the parts changed, and the
    # last one's.
    changed, since = np.divmod(np.arange(1, days.size + 1), often)
    by = np.array([renewed(lives, share * k) for k in range(often + 1)])
    fails = np.diff(changed * by[often] + by[since], prepend=0.0)
    changes = np.diff(changed, prepend=0)
    lasts = np.array([lasting(lives, share * k) for k in range(often + 1)])
    at_end = np.flatnonzero(np.diff(month, append=9))
    none = (lasts[often] ** changed * lasts[since])[at_end]
    net, years = 1.084 / 1.02 - 1, (last - first).days / YEAR
    worth = (1 + net) ** (-(days + 15 / 24) / YEAR)
    cost = failure * fails + change * changes
    npv = np.bincount(month, cost * worth)
    asked = functools.cache(
        lambda: failures_by_period(
            NonRepairable(
                surv.MixtureModel.from_params(
                    surv.Gamma, [each[1:] for each in lives], [0.42, 0.58]
                ),
                planned_cost=change,
                unplanned_cost=failure,
            ),
            DutyPlan(
                Shifts("Thu,Sat", "15:00", "21:45"), utilisation=share
            ).forecast(str(first), str(last)),
            "month",
            unit="starts",
            every=share * often,
            resets=False,
            discount=0.084,
            escalation=0.02,
            mc_samples=20,
            seed=1,
        )
    )
    rows = [
        ("expected_failures", np.bincount(month, fails), None),
        ("expected_planned", np.bincount(month, changes), None),
        ("expected_cost", np.bincount(month, cost), None),
        ("probability", 1 - none, None),
        ("expected_npv", npv, None),
        ("npv", npv.sum(), None),
        ("eac", a_year(npv.sum(), net, years), None),
    ]
    yield from by_fields(asked, "failures_by_period", rows, ", changed")


def least_with(values, chances, share: float) -> Optional[float]:
    """The least of the ``values`` that what is drawn is at most with a
    chance of ``share``; None where that is too close to call."""
    order = np.argsort(np.ravel(values), kind="stable")
    total = np.cumsum(np.ravel(chances)[order])
    if np.abs(total - share).min() < 3e-5:
        return None
    return float(np.ravel(values)[order][np.searchsorted(total, share)])


def reached(values: np.ndarray, share: float, given: float) -> float:
    """How large a share of the ``values`` is at most the ``given`` one:
    of those it may be said to be, that closest to ``share``."""
    room = 1e-9 * max(abs(given), 1e-300)
    low, high = np.mean(values < given - room), np.mean(values <= given + room)
    return float(np.clip(share, low, high))


@drawn(FOLLOWED + "; today's money, played 100,000 times")
@drawn_again
def how_far_a_month_may_go(rng):
    """How many failures and new parts a month of the same parts may take at
    worst (in 19 cases of 20) and at best, and all the months, what they
    then cost, and what that is worth today."""
    part = _a_part(rng, most=2.5, days=(30, 250))
    fails, _, planned, *_ = part.expected()
    periods, runs, mine = part.asked.ends.size, 4000, 100_000
    asked = functools.cache(
        lambda: part.by_period(mc_samples=runs, seed=int(rng.integers(1000)))
    )
    costs = part.played(rng, mine)
    one = int(rng.integers(periods))
    dates = np.bincount(part.asked.of(part.done), minlength=periods)
    for first, last in (one, one), (0, periods - 1):
        here, rows = slice(first, last + 1), []
        whole = here != slice(one, one + 1) or periods == 1
        counts = {}
        if not isinstance(part, Aged):  # (``single_parts.by_window`` has its)
            chances = _chances(part, first, last, fails[here], planned[here])
            failed, changed = np.indices(chances.shape)
            if part.kind == "replaced":
                changed = np.full_like(failed, dates[here].sum())
            counts = {
                "failures": failed,
                "planned": changed,
                "replacements": failed + changed,
                "cost": part.failure * failed + part.change * changed,
            }
            if part.kind in ("run to failure", "serviced"):
                del counts["planned"]
            if part.in_place:
                del counts["replacements"]
        for name, values in counts.items():
            for end, share in ("low", 0.05), ("high", 0.95):
                right = least_with(values, chances, share)
                if right is not None:
                    rows.append((f"{name}_{end}", right, None))
        words = f", {part.named}"
        yield from _of(asked, "failures_by_period", rows, one, whole, words)
        money = costs[:, here].sum(axis=1)
        for end, share in ("low", 0.05), ("high", 0.95):
            given = functools.partial(_ends, asked, f"npv_{end}", one, whole)
            yield Answer(
                f"failures_by_period npv_{end}{words}",
                functools.partial(_reached, money, share, given),
                share,
                standard_error=math.sqrt(
                    share * (1 - share) * (1 / runs + 1 / mine)
                ),
            )
    if not part.in_place and not isinstance(part, Aged):
        # (Each number of them added up: one less the chance of none is not 0
        # where nothing runs.)
        some = float(
            _chances(part, one, one, fails[[one]], planned[[one]])[1:].sum()
        )
        yield Answer(
            f"failures_by_period probability_in_period, {part.named}",
            lambda: asked().probability_in_period[one],
            some,
        )


def _chances(part, first, last, fails, planned) -> np.ndarray:
    """The chances of each number of failures and of changes there."""
    mean = fails.sum()
    most = int(mean + 7 * math.sqrt(mean) + 8 + 25 * part.life.dead)
    if part.in_place:
        # (One dead on arrival at the start is one failure of its own.)
        dead = part.life.dead if first == 0 and not part.age else 0.0
        numbers = np.arange(most + 1)
        chances = (1 - dead) * stats.poisson.pmf(numbers, mean - dead)
        chances += dead * stats.poisson.pmf(numbers - 1, mean - dead)
        return chances[:, None]
    many = 0
    if part.kind == "inspected":
        mean = planned.sum()
        many = min(int(mean + 7 * math.sqrt(mean) + 6), part.done.size)
    return part.counted(first, last, (most, many))


def _ends(asked, field: str, one: int, whole: bool) -> float:
    found = asked()
    return found.total[field] if whole else getattr(found, field)[one]


def _reached(money, share, given) -> float:
    return reached(money, share, given())


def _of(asked, name, rows, one: int, whole: bool, words: str):
    for field, right, size in rows:
        yield Answer(
            f"{name} {field}{words}",
            functools.partial(_ends, asked, field, one, whole),
            right,
            size,
        )


@drawn(FOLLOWED)
@drawn_again
def what_a_task_on_a_part_is_worth(rng):
    """What it is worth to replace a part, inspect it for a warning or
    service it on dates, by month (or week, or quarter) and in all, in
    today's money and not, on a plant that stands at times."""
    kind = str(rng.choice(KINDS[2:]))
    part = Tasked(rng, kind)
    if rng.random() < 0.3:
        part.discount = part.rises = None
    price = part.change
    if kind != "replaced":
        price = part.failure * float(np.exp(rng.uniform(np.log(1e-4), 0.0)))
    asked = shared.Asked(lambda: part.worth(price))
    if asked.refusal is not None:  # so there is nothing to set it against
        yield Answer(f"task_value with_task, {kind}", asked.of(float), np.nan)
        return
    fails, worth, planned, planned_worth, _ = part.expected()
    left, left_worth, *_ = part.expected(tasked=False)
    periods = part.asked.ends.size
    when = part.asked.of(part.done)
    times = np.bincount(when, minlength=periods)
    spent = price * np.bincount(when, part.clock.worth_at(part.done), periods)
    change = 0.0 if kind == "replaced" else part.change
    cost = part.failure * fails + change * planned + price * times
    without = part.failure * left
    pay = part.failure * worth + change * planned_worth + spent
    avoided = part.failure * left_worth
    if part.discount is None:
        pay, avoided, spent = cost, without, price * times
    rows = [
        ("model_times", part.ran, part.clock.total),
        ("with_task", pay, None),
        ("without_task", avoided, None),
        ("value", avoided - pay, avoided + pay),
        ("task_cost", spent, None),
        ("cost_with", cost, None),
        ("cost_without", without, None),
        ("failures_with", fails, None),
        ("failures_without", left, None),
        ("failures_avoided", left - fails, left + fails),
        ("total.count", part.done.size, None),
        ("total.with_task", pay.sum(), None),
        ("total.without_task", avoided.sum(), None),
        ("total.value", (avoided - pay).sum(), (avoided + pay).sum()),
        ("total.failures_with", fails.sum(), None),
    ]
    if kind == "inspected":
        rows.append(("found", planned, None))
    if part.discount is not None:
        for name, money in ("with_task", pay), ("without_task", avoided):
            yearly = a_year(money.sum(), part.net, part.years)
            rows.append((f"eac.{name}", yearly, None))
    yield from by_fields(
        asked, "task_value", rows, f", {kind}", min(part.failure, price)
    )


class Tested:
    """A protective device of a life made of stages on a plant that stands
    at times, tested on dates: every state it can be in is followed through
    each run (``schedules.a_device``)."""

    def __init__(self, rng):
        self.plant = plant = Plant(rng, rates=False, days=(30, 350))
        self.asked = Asked(rng, plant)
        self.discount, self.rises, self.net = of_money(rng)
        rate = float(np.log1p(self.net))
        self.clock = clock = Clock(plant, "hours", rate)
        self.task, self.done, _ = done_by_date(rng, plant, "hours")
        # A quarter of an hour it runs, in its own hours, and how many of
        # them have run by each quarter of the forecast.
        self.step = plant.share / 4
        self.runs = np.rint(clock.ran / self.step).astype(int)
        life, asked = a_plan(rng, 0.5, one=True)
        mean = max(clock.total, 24.0) / float(10 ** rng.uniform(-1.3, 0.9))
        self.life = dataclasses.replace(
            life, routes=tuple((p, k, r / mean) for p, k, r in life.routes)
        )
        self.age = mean * float(rng.choice([0.0, rng.uniform(0, 1.5)]))
        # A test ends before the next: so many quarters of running.
        at = np.unique(self.runs[self._at(self.done)])
        least = min(np.diff(at), default=60)
        self.lasting = int(rng.choice([0, rng.integers(0, min(least, 60))]))
        self.prices = asked | {
            "demand_rate": asked["demand_rate"] / mean,
            "test_duration": self.lasting * self.step,
        }

    def _at(self, real) -> np.ndarray:
        """Quarters since the forecast's start (whole ones)."""
        at = np.asarray(real) - self.plant.begin
        assert np.all(at == np.rint(at))
        return at.astype(int)

    def followed(self, rate: float, done) -> Tuple[Dict, np.ndarray]:
        """What each count comes to in each period, in the money of the start
        at ``rate`` a quarter of an hour, with tests ``done`` then; and the
        chance that it is failed or off line as each period starts."""
        prices = self.prices
        shows = prices["demand_rate"] * prices["demands_reveal"]
        chain = a_device(self.life, shows, prices["coverage"], self.age)
        n, last = len(chain.states), self.runs[-1]
        # (Money that grows or shrinks with the time, as all states do.)
        chain.rates[np.arange(n), np.arange(n)] -= rate / self.step
        tests: Dict[int, List[str]] = {}
        for at in self._at(done):
            ran = self.runs[at]
            if any(self.runs[k] == ran for k in tests if "start" in tests[k]):
                continue  # (at one time on its clock they are one test)
            tests.setdefault(int(at), []).append("start")
            if ran + self.lasting <= last or not self.lasting:
                back = max(
                    int(np.searchsorted(self.runs, ran + self.lasting)), at
                )
                tests.setdefault(back, []).append("back")
        ends = self._at(self.asked.ends)
        turns = np.flatnonzero(np.diff(np.diff(self.runs), prepend=-1))
        marks = sorted({0, *turns, *tests, *ends})
        down = np.array([state[0] != "up" for state in chain.states])
        row, now, counted, begun = chain.start.copy(), 0, [], []
        for at in marks:
            if self.runs[at] > self.runs[now]:
                row = chain._passed(row, at - now, self.step)
            elif at > now:
                row = np.r_[row[:n] * np.exp(-rate * (at - now)), row[n:]]
            now = at
            if at in ends:
                counted.append(row[n:].copy())
                row[n:] = 0.0
            for task in tests.get(at, []):
                row = row @ chain.tasks[task]
            if at == 0 or at in ends:
                begun.append(row[:n] @ down)
        by_period = np.array(counted)
        return (
            {name: by_period[:, i] for name, i in chain.names.items()},
            np.array(begun[:-1]),
        )


@drawn("every state followed through each run (chain.Chain)")
def what_a_test_on_shifts_is_worth(rng):
    """What it is worth to test a protective device on dates, by month and in
    all, on a plant that stands at times: a test may take time and miss some
    failures, and a demand may show one."""
    device = Tested(rng)
    if rng.random() < 0.3:
        device.discount = device.rises = None
    prices, clock = device.prices, device.clock
    ran = np.diff(clock.at(device.asked.ends), prepend=0.0)
    counts, begun = device.followed(0.0, device.done)
    never, failed = device.followed(0.0, device.done[:0])
    times = np.bincount(
        device.asked.of(device.done), minlength=device.asked.ends.size
    )

    def money(counts, tests):
        return costs(counts | {"tests": tests}, prices)

    pay, avoided = money(counts, times), money(never, 0.0)
    cost, without = pay, avoided
    if device.discount is not None:
        spent = np.bincount(
            device.asked.of(device.done),
            clock.worth_at(device.done),
            device.asked.ends.size,
        )
        pay = money(device.followed(clock.rate, device.done)[0], spent)
        avoided = money(device.followed(clock.rate, device.done[:0])[0], 0.0)

    def share(counts, begun):
        with np.errstate(invalid="ignore", divide="ignore"):
            down = (counts["failed"] + counts["testing"]) / ran
        return np.where(ran > 0, down, begun)

    asked = functools.cache(
        lambda: task_value(
            dataclasses.replace(device.task, cost=prices["test_cost"]),
            finds(device.life, prices),
            device.plant.forecast(),
            age=device.age,
            unit="hours",
            discount=device.discount,
            escalation=device.rises,
            period=device.asked.period,
            year_start=device.asked.year_start,
        )
    )
    meets = prices["demand_rate"]
    # (The demands that come while a test has it off line are missed too.)
    missed = counts["failed"] + counts["testing"]
    rows = [
        ("with_task", pay, None),
        ("without_task", avoided, None),
        ("cost_with", cost, None),
        ("cost_without", without, None),
        ("failures_with", meets * missed, None),
        ("failures_without", meets * never["failed"], None),
        ("found", counts["found"], None),
        ("unavailability_with", share(counts, begun), None),
        ("unavailability_without", share(never, failed), None),
        ("total.count", device.done.size, None),
        ("total.with_task", pay.sum(), None),
        ("total.without_task", avoided.sum(), None),
        ("total.value", (avoided - pay).sum(), (avoided + pay).sum()),
        ("total.found", counts["found"].sum(), None),
    ]
    yield from by_fields(asked, "task_value", rows, ", tested")


# -- for ever ----------------------------------------------------------------


class Shifted:
    """Shifts that go on for ever, the same each week, from some time of a
    first day; and a task every so many days from a later one."""

    WEEK = 7 * DAY

    def __init__(self, rng):
        given, runs = some_shifts(rng)
        self.share = float(rng.choice([1.0, 1.0, 0.8]))
        self.step = self.share / 4  # what a quarter of an hour runs
        self.on = np.zeros(self.WEEK, bool)
        for day, start, long in runs:
            on = np.arange(day * DAY + start, day * DAY + start + long)
            self.on[on % self.WEEK] = True
        self.hours = self.on.sum() * self.step  # a week
        # In quarters of an hour from the Monday before the first day.
        first = int(rng.integers(7))
        self.begin = first * DAY + int(rng.choice([0, rng.integers(DAY)]))
        self.window = int(rng.integers(30, 800))
        self.monday = MONDAY + 7 * int(rng.integers(52))
        self.usage = functools.cache(
            lambda: DutyPlan(Shifts(given), utilisation=self.share).forecast(
                said(self.monday, self.begin),
                said(self.monday + first + self.window),
            )
        )
        self.every = int(
            rng.choice([7 * rng.integers(1, 27), rng.integers(5, 200)])
        )
        self.due = (first + int(rng.integers(1, 1 + self.every))) * DAY
        self.discount = float(rng.uniform(0.01, 0.2))
        self.rises = None
        if rng.random() < 0.3:
            self.rises = self.discount * float(rng.uniform(0, 0.6))
        self.rate = float(
            np.log((1 + self.discount) / (1 + (self.rises or 0)))
        )

    def task(self, cost: float) -> Task:
        day = day_of(self.monday + self.due // DAY)
        return Task(
            "the task",
            every=Recurrence.every(self.every, "days", day),
            cost=cost,
        )

    def passed(self, chain: Chain, rows, start: int, stop: int, tasks, rate):
        """``rows`` of what a ``chain`` on the hours it runs comes to, taken
        from one quarter of an hour to another, in the money of the start at
        ``rate`` a quarter; and with ``tasks`` done at midnight of each day
        they are due on."""
        n = len(chain.states)
        on = self.on[np.arange(start, stop) % self.WEEK]
        turns = start + 1 + np.flatnonzero(on[1:] != on[:-1])
        due = np.arange(self.due, stop, self.every * DAY)
        due = due[due >= start] if tasks else due[:0]
        now = start
        for at in np.unique(np.r_[turns, due, stop]).tolist():
            if at > now and on[now - start]:
                rows = chain._passed(rows, at - now, self.step)
            elif at > now:
                rows = rows.copy()
                rows[:, :n] *= math.exp(-rate * (at - now))
            now = at
            if at in due and at < stop:
                for task in tasks:
                    rows = rows @ chain.tasks[task]
        return rows

    def for_ever(self, chain: Chain, tasks=()) -> Dict:
        """What each count of the ``chain`` comes to without end, in the
        money of the start. The rows of it that a round of whole weeks and
        of the task's days takes on add up as a geometric series."""
        n, rate = len(chain.states), self.rate / (YEAR * DAY)
        chain.rates[np.arange(n), np.arange(n)] -= rate / self.step
        once = self.WEEK
        if tasks:
            once = math.lcm(7, self.every) * DAY
        start = self.due if tasks else self.begin
        row = chain.start[None, :].copy()
        row = self.passed(chain, row, self.begin, start, tasks, rate)
        rows = np.eye(len(chain.start))[:n]
        rows = self.passed(chain, rows, start, start + once, tasks, rate)
        later = np.linalg.solve(np.eye(n) - rows[:, :n], rows[:, n:])
        found = row[0, n:] + row[0, :n] @ later
        return {name: found[i] for name, i in chain.names.items()}


def a_part(life: Stages, age: float) -> Chain:
    """A part replaced by a new one at once when it fails, and by a task,
    ``"replace"``: its ``failures``, those of parts dead on arrival as they
    are put in."""
    dead = life.at_once / (1 - life.at_once)
    new = [(p, stage) for p, stage in life.begins()]

    def moves(stage):
        (route, left), pace = stage, life.rate(stage)
        if left > 1:
            return [(pace, (route, left - 1), {})]
        return [(pace * p, s, {"failures": 1 + dead}) for p, s in new]

    def replace(stage):
        return [(p, s, {"failures": dead, "replaced": 1.0}) for p, s in new]

    begun = {"failures": 0.0 if age else dead, "replaced": 0.0}
    start = {stage: p for p, stage in life.begins(age)}
    return Chain(start, moves, tasks={"replace": replace}, begun=begun)


@drawn("each week's states followed, and the weeks added up (chain.Chain)")
def what_a_part_costs_for_ever(rng):
    """What the failures of a part on shifts, and new ones on dates, come to
    for ever in today's money: replaced as it fails alone, or every so many
    days too."""
    shifts = Shifted(rng)
    mean = shifts.hours * 52 * float(10 ** rng.uniform(-1, 1))
    life = staged_life(rng, mean)
    age = mean * float(rng.choice([0.0, rng.uniform(0, 1.5)]))
    failure = float(rng.integers(100, 100_000))
    price = failure * float(np.exp(rng.uniform(np.log(1e-3), np.log(0.99))))
    tasks = ("replace",)
    never, done = (
        shifts.for_ever(a_part(life, age), tasks[:k]) for k in (0, 1)
    )
    alone = failure * never["failures"]
    kept = failure * done["failures"]
    kept += price * done["replaced"]
    part = NonRepairable(life.model(), unplanned_cost=failure)
    more = {
        "age": age,
        "unit": "hours",
        "discount": shifts.discount,
        "escalation": shifts.rises,
        "for_ever": True,
    }
    left = functools.cache(
        lambda: failures_by_period(
            part, shifts.usage(), "quarter", mc_samples=20, seed=1, **more
        )
    )
    renewed = functools.cache(
        lambda: task_value(
            shifts.task(price), Replaces(part), shifts.usage(), **more
        )
    )
    yield from by_fields(
        left,
        "failures_by_period",
        [
            ("total.npv_for_ever", alone, None),
            ("total.eac_for_ever", alone * shifts.rate, None),
        ],
    )
    yield from by_fields(
        renewed,
        "task_value",
        [
            ("total.with_task_for_ever", kept, None),
            ("total.without_task_for_ever", alone, None),
            ("total.value_for_ever", alone - kept, alone + kept),
            ("eac_for_ever.with_task", kept * shifts.rate, None),
            ("eac_for_ever.without_task", alone * shifts.rate, None),
        ],
        ", replaced",
    )


@drawn("each week's states followed, and the weeks added up (chain.Chain)")
def what_a_test_on_shifts_costs_for_ever(rng):
    """What the tests of a protective device on shifts, and what it meets
    failed, come to for ever in today's money."""
    shifts = Shifted(rng)
    mean = shifts.hours * 52 * float(10 ** rng.uniform(-1, 1))
    life, prices = a_plan(rng, 0.5, one=True)
    prices |= {"demand_rate": prices["demand_rate"] / mean}
    prices["test_duration"] = 0.0
    life = dataclasses.replace(
        life, routes=tuple((p, k, r / mean) for p, k, r in life.routes)
    )
    age = mean * float(rng.choice([0.0, rng.uniform(0, 1.5)]))
    shows = prices["demand_rate"] * prices["demands_reveal"]
    never, done = (
        shifts.for_ever(a_device(life, shows, prices["coverage"], age), tasks)
        for tasks in ((), ("start", "back"))
    )
    alone, kept = costs(never, prices), costs(done, prices)
    asked = functools.cache(
        lambda: task_value(
            shifts.task(prices["test_cost"]),
            finds(life, prices),
            shifts.usage(),
            age=age,
            unit="hours",
            discount=shifts.discount,
            escalation=shifts.rises,
            for_ever=True,
        )
    )
    yield from by_fields(
        asked,
        "task_value",
        [
            ("total.with_task_for_ever", kept, None),
            ("total.without_task_for_ever", alone, None),
            ("total.value_for_ever", alone - kept, alone + kept),
            ("eac_for_ever.with_task", kept * shifts.rate, None),
        ],
        ", tested",
    )


@problem("closed forms: a constant failure rate, and a service like the last")
def due_on_the_edges():
    """A part already past the age it is changed at, so changed as the
    forecast starts; and a unit made as new every so many days, for ever,
    whose services fall about each year's end."""
    begin, days, rate = "2026-01-01", 90, math.log(1.1) / 365.25
    fails, price, change = 1 / 400, 700.0, 600.0
    part = NonRepairable(
        surv.Exponential.from_params([fails]),
        planned_cost=change,
        unplanned_cost=price,
    )
    end = date(2026, 1, 1) + timedelta(days)
    ask = functools.cache(
        lambda: failures_by_period(
            part,
            UsageForecast.calendar(begin, end),
            "month",
            every=150.0,
            resets=True,
            age=150.0,
            unit="days",
            discount=0.1,
        )
    )
    ends = np.array([0.0, 31.0, 59.0, 90.0])
    worth = price * fails * -np.diff(np.exp(-rate * ends)) / rate
    worth[0] += change
    said = "failures_by_period "
    yield Answer(
        said + "expected_npv, changed at once",
        lambda: ask().expected_npv,
        worth,
    )
    yield Answer(said + "npv, changed at once", lambda: ask().npv, worth.sum())
    unit = UnitPlan(
        surv.Weibull.from_params([1000.0, 2.0]),
        "instant",
        imperfect_repair=ImperfectRepair(q=1.0),
        prices=Prices(repair=500.0),
    )
    for every in (30, 90, 150, 300):
        rule = Recurrence.every(every, "days", begin)
        x = rate * every
        each = 1000.0 * (1 - (1 + x) * math.exp(-x)) / (1000.0 * rate) ** 2
        yield Answer(
            f"task_value total.with_task_for_ever, every {every} days",
            functools.partial(
                lambda rule: task_value(
                    Task("service", every=rule, cost=0),
                    Services(unit, Restoration(0.0)),
                    UsageForecast.calendar(begin, "2027-01-01"),
                    unit="days",
                    discount=0.1,
                    for_ever=True,
                ).total["with_task_for_ever"],
                rule,
            ),
            each / -math.expm1(-x),
        )
