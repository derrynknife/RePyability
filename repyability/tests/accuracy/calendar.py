"""The calendar: what equipment has run by any moment and when it gets to a
reading, when tasks fall due and what they come to, and what the failures
of a part come to on dates, in each month and in today's money.

A site's year is walked a quarter of an hour at a time (``on_site``), or a
plan of many kinds of days a minute at a time (``test_schedule_walked``). A
part's failures are summed over its renewals (``lives``) on the operating
time that the walk gives.
"""

import dataclasses
import functools
import random
from typing import Any, Dict, List

import numpy as np
import surpyval as surv

from repyability.schedule import (
    DutyPlan,
    Rate,
    Shifts,
    Task,
    Usage,
    work_by_period,
)
from repyability.tests import test_schedule_walked as by_minute
from repyability.tests.accuracy.by_rule import (
    WEEK,
    WEEKEND,
    Days,
    Rule,
    a_rule,
    walked,
)
from repyability.tests.accuracy.on_site import (
    BEFORE,
    DAY,
    ZONES,
    Gauge,
    Site,
    Working,
    period_starts,
    said,
)
from repyability.tests.accuracy.standard import Answer, drawn

WALKED = "the site's year walked a quarter of an hour at a time (on_site)"
PERIODS = ("day", "week", "month", "quarter", "year")
#: The days of a year of money.
YEAR = 365.25
#: What a moment (in quarters of an hour) and a number are held to: a
#: thousandth of these, so that each is exact but for its rounding.
MOMENT, NUMBER = 1e-3, 1e-6


def rounding(reading) -> np.ndarray:
    """The same for a meter's ``reading``."""
    return 1e-3 + 1e-7 * np.abs(reading)


def clock(quarter: int) -> str:
    return f"{quarter % DAY // 4:02d}:{quarter % 4 * 15:02d}"


# -- what has run, and when it gets to a reading ------------------------------


def some_shifts(rng):
    """Shifts of a week, none within a quarter of an hour of another, as
    given to ``Shifts`` and as ``(day of the week, start, length)`` in
    quarters, with the days a run lasts over (one that stops at the time
    it starts goes on into the next day's)."""
    taken = np.zeros(7 * DAY, bool)
    given, runs = [], []
    for _ in range(int(rng.integers(1, 4))):
        days = np.sort(rng.choice(7, int(rng.integers(1, 7)), replace=False))
        start = int(rng.integers(DAY))
        kind = str(rng.choice(["by day", "by day", "all day", "hours"]))
        long = DAY if kind == "all day" else int(rng.integers(8, 80))
        if kind == "hours":
            days, long = days[:1], int(rng.integers(8, 5 * DAY))
        each = [
            np.arange(day * DAY + start - 1, day * DAY + start + long + 1)
            for day in days
        ]
        asked = np.unique(np.concatenate(each) % taken.size)
        if taken[asked].any():
            continue
        if kind != "all day" and asked.size < sum(e.size for e in each):
            continue
        taken[asked] = True
        named = ", ".join(WEEK[day] for day in days)
        stop = long / 4 if kind == "hours" else clock(start + long)
        given.append((named, clock(start), stop))
        for day in days:
            # Whole days that follow each other are one run.
            if kind == "all day" and (day - 1) % 7 in days:
                continue
            last = 1
            while kind == "all day" and (day + last) % 7 in days:
                last += 1
            runs.append((int(day), start, last * long))
    return given, runs


def usual_shifts(rng):
    """The same, of a plant like most: a run on each working day, or one
    from Monday on, from midnight or from the morning."""
    start = 4 * int(rng.choice([0, 0, 6, 8]))
    if rng.random() < 0.3:
        hours = int(rng.choice([60, 104, 120]))
        return [("Mon", clock(start), float(hours))], [(0, start, 4 * hours)]
    days = range(int(rng.choice([5, 5, 6, 7])))
    long = 4 * int(rng.choice([8, 8, 10, 16]))
    named = ", ".join(WEEK[day] for day in days)
    runs = [(day, start, long) for day in days]
    return [(named, clock(start), clock(start + long))], runs


def lay(site: Site, runs) -> list:
    """Each week's ``runs`` on the site's walk, in real quarters."""
    found = []
    for day in range(-40, 400):
        for week, start, long in runs:
            if said(day).weekday() == week:
                at = site.when(day, start), site.when(day, start + long)
                found.append((int(at[0]), int(at[1])))
    return sorted(found)


class Plant:
    """Equipment drawn for a site: its duty plan as a user gives it, and the
    gauges the walk gives."""

    def __init__(self, rng, zones=ZONES, rates=True, days=(10, 80)):
        self.site = site = Site(zones[int(rng.integers(len(zones)))])
        # Inside the year, and most over a change of the clock.
        self.long = int(rng.integers(*days))
        self.first = int(rng.integers(5, 360 - min(self.long, 354)))
        changes = site.changes // DAY - BEFORE
        changes = changes[(changes > 45) & (changes < 330)]
        if changes.size and rng.random() < 0.8:
            change = int(rng.choice(changes))
            self.first = change - int(rng.integers(min(self.long, 40)))
            self.first = max(min(self.first, 360 - self.long), 5)
        usual = rng.random() < 0.4
        if usual:
            # From a Monday, or the first of a month, to another.
            last = self.first + self.long
            begins = np.array(
                period_starts(str(rng.choice(["month", "week"])))
            )
            self.first = int(begins[begins <= self.first][-1])
            self.long = int(begins[begins >= last][0]) - self.first
        working = Working(site)
        shut: list = []
        if rng.random() < 0.4:
            day = self.first + int(rng.integers(self.long))
            ends = int(rng.integers(DAY)), int(rng.integers(1, 9 * DAY))
            ends = ends[0], ends[0] + ends[1]
            shut.append((said(day, ends[0]), said(day, ends[1])))
            working.shut(*(int(site.when(day, end)) for end in ends))
        if rng.random() < 0.3:
            week, start = int(rng.integers(7)), int(rng.integers(DAY))
            long = int(rng.integers(8, 60))
            shut.append((WEEK[week], clock(start), clock(start + long)))
            for run in lay(site, [(week, start, long)]):
                working.shut(*run)
        self.share = float(rng.choice([1.0, 1.0, 0.9, 0.8, 0.7]))
        parts: List[object] = []
        self.by_runs = usual or not rates or rng.random() < 0.6
        if self.by_runs:
            given, runs = (usual_shifts if usual else some_shifts)(rng)
            parts.append(Shifts(given))
            laid = lay(site, runs)
            working.runs(laid, self.share)
        else:
            amount, per = int(rng.integers(1, 20)), str(rng.choice(PERIODS))
            amount *= {"day": 1, "week": 7, "month": 28}.get(per, 80)
            parts.append(Rate(amount, per=per))
            working.rate("hours", amount, per, self.share)
        if rng.random() < 0.6:
            amount = float(rng.integers(20, 900))
            per = str(rng.choice(["hour", *PERIODS]))
            parts.append(Rate(amount, per=per, meter="km"))
            working.rate("km", amount, per, self.share)
        more: Dict[str, Any] = {}
        if self.by_runs and rng.random() < 0.3:
            more["per_run"] = {"cycles": 3.0}
            working.added["cycles"] = 3.0 * working.added["starts"]
        if rng.random() < 0.3:
            more["per_hour"] = {"tonnes": 40.0}
            working.added["tonnes"] = 40.0 * working.added["hours"]
        self.plan = DutyPlan(
            background=parts,
            time_zone=site.zone,
            outages=shut,
            utilisation=self.share,
            **more,
        )
        self.working = working
        early, late = rng.choice([0, 1], 2) * rng.integers(DAY, size=2)
        self.start = self.first, 0 if usual else int(early)
        self.stop = self.first + self.long, 0 if usual else int(late)
        self.begin, self.end = (
            int(site.when(*at)) for at in (self.start, self.stop)
        )
        # The meters are read as it starts, or some days before or after.
        read = self.start
        if rng.random() < 0.4:
            read = self.first + int(rng.integers(-5, 6)), read[1]
        self.read = None if read == self.start else said(*read)
        self.readings = {
            meter: float(rng.integers(100_000))
            for meter in working.added
            if rng.random() < 0.8
        }
        self.gauges: Dict[str, Gauge] = {}
        for meter in working.added:
            at, reads = self.begin, 0.0
            if meter in self.readings:
                at, reads = int(site.when(*read)), self.readings[meter]
            self.gauges[meter] = working.gauge(meter, reads, at)

    def forecast(self):
        return self.plan.forecast(
            said(*self.start),
            said(*self.stop),
            readings=self.readings,
            read_at=self.read,
        )

    def stops(self) -> np.ndarray:
        """The real quarters at which it stops running."""
        on = self.working.added["hours"] > 0
        return np.flatnonzero(on[:-1] & ~on[1:]) + 1


def a_moment(rng, plant: Plant) -> float:
    """A real quarter in the forecast, or part way through one, or one at
    which a run starts or stops or the clock changes."""
    kind, low, high = rng.random(), plant.begin, plant.end
    if kind < 0.3:
        on = plant.working.added["hours"] > 0
        edges = np.flatnonzero(np.diff(on)) + 1
        edges = np.r_[edges, plant.site.changes]
        edges = edges[(edges >= low) & (edges <= high)]
        if edges.size:
            return float(rng.choice(edges))
    at = float(rng.integers(low, high))
    return at if kind < 0.6 else at + round(float(rng.random()) * 900) / 900


@drawn(WALKED)
def what_a_plant_has_run(rng):
    """What equipment on shifts, or at a rate, has run by any moment and in
    each day, week, month, quarter or year, over a change of the clocks."""
    plant = Plant(rng)
    site, gauges = plant.site, plant.gauges
    ask = functools.cache(plant.forecast)
    moments = [a_moment(rng, plant) for _ in range(12)] + [plant.end]
    given = [site.instant(at) for at in moments]
    period = str(rng.choice(PERIODS))
    year_start = int(rng.integers(1, 13)) if rng.random() < 0.3 else 1
    starts = site.when(np.array(period_starts(period, year_start)))
    inside = starts[(starts > plant.begin) & (starts < plant.end)]
    ends = np.r_[inside, plant.end]
    edges = np.r_[plant.begin, ends]
    said_by = functools.cache(
        lambda: ask().by_period(period, year_start=year_start)
    )
    yield Answer(
        "UsageForecast.by_period ends",
        lambda: moments_of(site, said_by().ends, len(ends)),
        ends,
        MOMENT,
    )
    for meter, gauge in gauges.items():
        yield Answer(
            f"UsageForecast.at {meter}",
            functools.partial(
                lambda meter: [ask().at(at)[meter] for at in given], meter
            ),
            gauge.at(moments),
            rounding(gauge.at(moments)),
        )
        read = gauge.at(edges, before=True)
        for field, right in ("usage", np.diff(read)), ("at_end", read[1:]):
            yield Answer(
                f"UsageForecast.by_period {field}",
                functools.partial(
                    lambda field, meter: shaped(
                        getattr(said_by(), field)[meter], len(ends)
                    ),
                    field,
                    meter,
                ),
                right,
                rounding(read[1:]),
            )
    low, high = sorted(a_moment(rng, plant) for _ in range(2))
    if high - low > 1:
        between = tuple(site.instant(at) for at in (low, high))

        def over(meter: str) -> float:
            first, last = gauges[meter].at([low, high], before=True)
            return last - first

        hours = over("hours")
        yield Answer(
            "UsageForecast.duty",
            lambda: ask().duty(*between),
            4 * hours / (high - low),
            NUMBER,
        )
        for meter in gauges:
            if hours > 1e-6:
                yield Answer(
                    "UsageForecast.rate",
                    functools.partial(
                        lambda meter: ask().rate(meter, "hours", *between),
                        meter,
                    ),
                    over(meter) / hours,
                    rounding(over(meter) / hours),
                )
                yield _at_usage(rng, ask, meter, over(meter) / hours, between)


def _at_usage(rng, ask, meter: str, rate: float, between) -> Answer:
    """A Weibull life in running hours, each unit of another meter as good
    as so many more hours, at the rate the meter moves at in the hours."""
    scale, shape = float(rng.uniform(500, 5000)), float(rng.uniform(0.7, 4))
    each = float(rng.uniform(0.1, 2.0)) / max(rate, 1e-3)
    life = surv.WeibullEquivalence.from_params([scale, shape, each])
    ages = scale * np.array([0.05, 0.3, 1.0])
    return Answer(
        "UsageForecast.life_at_usage",
        lambda: ask().life_at_usage(life, meter, "hours", *between).ff(ages),
        -np.expm1(-((ages * (1 + each * rate) / scale) ** shape)),
    )


def moments_of(site: Site, moments, many: int) -> np.ndarray:
    return shaped([site.real(at) for at in moments], many)


def shaped(given, many: int) -> np.ndarray:
    """``given``, if there are as ``many`` as there should be."""
    given = np.asarray(given, float)
    return given if given.shape == (many,) else np.full(many, np.nan)


#: How many of a meter's units make one of a life's unit.
UNITS = {
    "minutes": ("hours", 1 / 60),
    "hours": ("hours", 1.0),
    "days": ("hours", 24.0),
    "weeks": ("hours", 168.0),
    "years": ("hours", 8766.0),
    "km": ("km", 1.0),
    "miles": ("km", 1.609344),
    "starts": ("starts", 1.0),
    "tonnes": ("tonnes", 1.0),
}


@drawn(WALKED)
def when_it_gets_there(rng):
    """When equipment gets to a reading, or has run so long, with the stops
    before and after it, when limits by use fall due, and its duty as
    steps."""
    plant = Plant(rng)
    site, gauges = plant.site, plant.gauges
    ask = functools.cache(plant.forecast)
    unit = str(rng.choice([u for u, (m, _) in UNITS.items() if m in gauges]))
    meter, scale = UNITS[unit]
    gauge = gauges[meter]
    yield Answer(
        "UsageForecast.reading", lambda: ask().reading(unit)[1], scale
    )
    begun, ended = gauge.at([plant.begin, plant.end])
    # In model time a run's start counts just after it, at 0 too.
    zero = gauge.at(plant.begin, before=True)
    # One it gets to as the forecast ends (a start then) counts.
    span = ended - begun
    moments = [a_moment(rng, plant) for _ in range(12)]
    yield Answer(
        "UsageForecast.model_time",
        lambda: ask().model_time([site.instant(a) for a in moments], unit),
        (gauge.at(moments, before=True) - zero) / scale,
        rounding(gauge.at(moments)) / scale,
    )

    def reached(reading: float) -> float:
        """The real quarter at which it gets to one past the start."""
        at = gauge.reaches(reading)
        return max(at, plant.begin) if at <= plant.end else -1.0

    ahead = span * np.r_[rng.random(8), 0.0, 1.0 + rng.random(2)] + 1e-3
    ahead[8] = 0.0
    if meter == "starts":
        ahead = np.ceil(ahead)
    yield Answer(
        "UsageForecast.moment",
        lambda: [site.real(ask().moment(x / scale, unit)) for x in ahead],
        [reached(zero + x) if x else plant.begin for x in ahead],
        MOMENT,
    )
    if plant.by_runs and meter in ("hours", "tonnes"):
        # Readings it gets to just as a run stops, said to a few places.
        stops = plant.stops()
        stops = stops[(stops > plant.begin) & (stops <= plant.end)]
        last = gauge.at(rng.permutation(stops)[:6]) - begun
        last = np.round(last / scale, 6) * scale
        yield Answer(
            "UsageForecast.moment as a run stops",
            lambda: [site.real(ask().moment(x / scale, unit)) for x in last],
            [reached(begun + x) for x in last],
            MOMENT,
        )
    asked = begun + np.r_[ahead[:5], -1.0]
    asked = asked[asked >= 0]
    found = functools.cache(lambda x: ask().when(**{meter: x}))
    yield Answer(
        "UsageForecast.when moment",
        lambda: [site.real(found(x).moment) for x in asked],
        [reached(x) if x > begun else -1.0 for x in asked],
        MOMENT,
    )
    yield Answer(
        "UsageForecast.when already_reached",
        lambda: [found(x).already_reached for x in asked],
        asked <= begun,
        NUMBER,
    )
    if plant.by_runs and meter in ("hours", "tonnes"):
        # The stops either side, those before the forecast not known of.
        stops = plant.stops()
        since = plant.begin
        if plant.read is not None:
            since = min(since, int(site.real_of(plant.read)))
        for x in asked:
            at = reached(x)
            if x <= begun or at < 0:
                continue
            before = stops[(stops > since) & (stops < at - 1e-6)]
            after = stops[stops >= at - 1e-6]
            yield Answer(
                "UsageForecast.when last_stop_before",
                functools.partial(
                    lambda x: site.real(found(x).last_stop_before), x
                ),
                before[-1] if before.size else -1.0,
                MOMENT,
            )
            yield Answer(
                "UsageForecast.when next_stop_after",
                functools.partial(
                    lambda x: site.real(found(x).next_stop_after), x
                ),
                after[0],
                MOMENT,
            )
    yield from _due(rng, plant, ask, meter)
    steps = functools.cache(ask().schedule)
    grid = np.unique(rng.integers(plant.begin, plant.end, 200)).astype(int)
    run = plant.working.added["hours"][grid] * 4
    yield Answer(
        "UsageForecast.schedule shares",
        lambda: _stepped(steps(), (grid - plant.begin) / 4),
        run,
        NUMBER,
    )
    if meter == "km":
        yield Answer(
            "UsageForecast.schedule shares",
            lambda: _stepped(
                ask().schedule("days", use="km"), (grid - plant.begin) / DAY
            ),
            plant.working.added["km"][grid] * DAY,
            rounding(plant.working.added["km"][grid] * DAY),
        )


def _stepped(steps, times) -> np.ndarray:
    """A duty's steps read at ``times``, from the first of each on."""
    at = np.searchsorted(np.array(steps.times), times + 1e-9, "right") - 1
    return np.array(steps.shares)[at]


def _due(rng, plant: Plant, ask, meter: str):
    """When a limit by use falls due in a part of the forecast."""
    gauge, site = plant.gauges[meter], plant.site
    low, high = plant.begin, plant.end
    span: dict = {}
    if rng.random() < 0.5 and high - low > 3:
        low, high = np.sort(rng.integers(low, high + 1, 2))
        if low == high:
            return
        span = {
            "start": site.instant(float(low)),
            "end": site.instant(float(high)),
        }
    begun, ended = gauge.at([low, high])
    every = (ended - begun) * float(rng.uniform(0.05, 1.5)) + 1e-3
    last = max(begun - every * float(rng.uniform(0, 4)), 0.0)
    if meter == "starts":
        every, last = float(np.ceil(every)), float(np.floor(last))
    elif begun and rng.random() < 0.2:
        # One is due just as it starts, so is late (at a rate, a hair before:
        # the walk's sum of it is not exact to the last digits).
        last = max(begun - every * int(rng.integers(1, 4)), 0.0)
        if meter != "hours":
            last = max(last - 1e-7, 0.0)
    elif plant.by_runs and meter == "hours" and rng.random() < 0.5:
        # Some are due just as runs stop: all, where they are all alike.
        stops = plant.stops()
        stops = stops[(stops > low) & (stops <= high)]
        if stops.size:
            # (Without what the walk's own sum rounds off.)
            last = round(float(begun), 7)
            every = round(float(gauge.at(rng.choice(stops))) - last, 7)
            every /= int(rng.integers(1, 15))
    never = rng.random() < 0.3
    limit = Usage(every, meter, first=last + every if never else None)
    due = last + every * np.arange(1, int((ended - last) / every) + 3)
    late = due[due <= begun + 1e-9][:1]
    ahead = due[(due > begun + 1e-9) & (due <= ended + 1e-9)]
    said_due = functools.cache(
        lambda: ask().due(limit, None if never else last, **span)
    )
    many = late.size + ahead.size
    yield Answer(
        "UsageForecast.due count", lambda: said_due().count, many, NUMBER
    )
    yield Answer(
        "UsageForecast.due overdue",
        lambda: said_due().overdue,
        late.size,
        NUMBER,
    )
    yield Answer(
        "UsageForecast.due readings",
        lambda: shaped(said_due().readings, many),
        np.r_[late, ahead],
        rounding(np.r_[late, ahead]),
    )
    yield Answer(
        "UsageForecast.due moments",
        lambda: moments_of(site, said_due().moments, many),
        [-1.0] * late.size + [gauge.reaches(x) for x in ahead],
        MOMENT,
    )


@drawn("the hours run by each run's end, for each number of them that go on")
def when_whole_runs_are_lost(rng):
    """When equipment gets to a reading where each run goes ahead only by
    chance: the day it has as likely as not, and those it has with 5% and
    95%."""
    site = Site(ZONES[int(rng.integers(len(ZONES)))])
    given, runs = some_shifts(rng)
    chance = round(float(rng.uniform(0.2, 0.99)), 3)
    first, long = int(rng.integers(5, 200)), int(rng.integers(10, 150))
    start = first, int(rng.choice([0, rng.integers(DAY)]))
    begin, end = (int(site.when(*at)) for at in (start, (first + long, 0)))
    laid = [
        (max(low, begin), min(high, end))
        for low, high in lay(site, runs)
        if high > begin and low < end
    ]
    reading = float(rng.integers(50_000))
    ask = functools.cache(
        lambda: DutyPlan(
            Shifts(given),
            time_zone=site.zone,
            utilisation=chance,
            lost="runs",
        ).forecast(
            said(*start), said(first + long), readings={"hours": reading}
        )
    )
    planned = sum(high - low for low, high in laid) / 4
    asked = planned * chance * rng.uniform(0.0, 1.2, 4)
    asked = np.round(asked, 2) + 0.013
    right = [when_reached(laid, chance, 4 * x) for x in asked]
    for i, field in enumerate(("earliest", "moment", "latest")):
        yield Answer(
            f"UsageForecast.when {field}, whole runs lost",
            functools.partial(
                lambda field: [
                    site.real(getattr(ask().when(hours=reading + x), field))
                    for x in asked
                ],
                field,
            ),
            [each[i] for each in right],
            MOMENT,
        )
    every = float(asked[0])
    due = [when_reached(laid, chance, 4 * every * n) for n in range(1, 60)]
    due = [each for each in due if each[1] >= 0]
    for i, field in enumerate(("earliest", "moments", "latest")):
        yield Answer(
            f"UsageForecast.due {field}, whole runs lost",
            functools.partial(
                lambda field: moments_of(
                    site,
                    getattr(ask().due(Usage(every), reading), field)[:59],
                    len(due),
                ),
                field,
            ),
            [each[i] for each in due],
            MOMENT,
        )


def when_reached(runs, chance: float, need: float) -> List[float]:
    """The first quarters of an hour by which ``runs`` have made ``need`` of
    them, each going ahead with a ``chance`` or not at all, with 5%, 50% and
    95% (-1 for never)."""
    found = [-1.0, -1.0, -1.0]
    ran = np.zeros(sum(high - low for low, high in runs) + 1)
    ran[0] = 1.0
    for low, high in runs:
        # What was run before it, from the most that is short of the need:
        # the need is met as this run makes up the rest.
        short = np.arange(
            np.ceil(need) - 1, np.ceil(need) - 1 - high + low, -1
        )
        short = short[(short >= 0) & (short < ran.size)].astype(int)
        short = short[need - short <= high - low]
        by = ran[int(np.ceil(need)) :].sum() + chance * np.cumsum(ran[short])
        for i, share in enumerate((0.05, 0.5, 0.95)):
            if found[i] < 0 and short.size and by[-1] >= share:
                at = int(np.argmax(by >= share))
                found[i] = low + need - short[at]
        shifted = np.r_[np.zeros(high - low), ran[: ran.size - high + low]]
        ran = (1 - chance) * ran + chance * shifted
    return found


# -- when tasks fall due, and what they come to -------------------------------

BY_DAY = "each day of the period looked at on its own (by_rule)"


def of_money(rng, most=0.2):
    """A yearly discount rate, how fast prices rise (or not at all), and
    what they come to together."""
    discount = float(rng.choice([0.0, rng.uniform(0.01, most)], p=[0.1, 0.9]))
    rises = None
    if rng.random() < 0.4:
        rises = float(rng.uniform(0.0, 0.06))
    return discount, rises, (1 + discount) / (1 + (rises or 0.0)) - 1


def a_year(npv, net: float, years: float) -> float:
    """The steady cost a year worth ``npv`` over ``years``."""
    rate = float(np.log1p(net))
    return npv / years if not rate else npv * rate / -np.expm1(-rate * years)


def some_visits(rng, days: Days, weekdays: bool) -> Rule:
    """When a crew comes: on a day or two of the week, every week or two, or
    on a day of the month."""
    while True:
        rule = a_rule(rng, days, interval=False, ends=False)
        if rule.given.rule == "yearly" or rule.moved != "skip":
            continue
        falls = rule.falls(rule.anchor, 500, 3000)
        if not (weekdays and np.isin(days.weekday[falls], WEEKEND).any()):
            return rule


class Job:
    """A task with one to three rules, as a user makes it."""

    def __init__(self, rng, days: Days, name: str, ends=True, least=5):
        many = int(rng.choice([1, 1, 2, 3]))
        # Either each leaves the weekends out or none does: an interval of
        # weeks that counted again from a Saturday would never fall.
        self.weekends, self.rules = rng.random() < 0.7, []
        self.resets = [None, None, None, True, False][int(rng.integers(5))]
        counted = False if self.resets else None
        while len(self.rules) < many:
            rule = a_rule(rng, days, ends=ends, least=least, counted=counted)
            if rule.kept[-7:].all() == self.weekends:
                self.rules.append(rule)
        self.visits = None
        if rng.random() < 0.4:
            self.visits = some_visits(rng, days, not self.weekends)
        self.last = None
        if rng.random() < 0.6:
            self.last = int(rng.integers(500, 1100))
            if not self.weekends:
                self.last -= max(days.weekday[self.last] - 4, 0)
        self.first, self.all_of_them = None, many > 1 and rng.random() < 0.3
        if self.last is None and ends and rng.random() < 0.4:
            self.first = int(rng.integers(900, 1800))
            if not self.weekends:
                self.first -= max(days.weekday[self.first] - 4, 0)
        self.tolerance = int(rng.integers(0, 10))
        self.price = float(rng.integers(1, 5000))
        self.hours = float(rng.integers(1, 80)) / 4
        first, *also = [rule.given for rule in self.rules]
        self.task = Task(
            name,
            every=first,
            also=also or None,
            which="last" if self.all_of_them else "first",
            first_due=None if self.first is None else days.date(self.first),
            last_done=None if self.last is None else days.date(self.last),
            visits=self.visits and self.visits.given,
            resets=self.resets,
            tolerance=self.tolerance,
            cost=self.price,
            duration=self.hours,
        )

    def walked(self, start: int, end: int):
        return walked(
            self.rules,
            self.resets,
            self.visits,
            start,
            end,
            self.last,
            self.first,
            self.all_of_them,
        )


def numbered(days: Days, dates, many: int) -> np.ndarray:
    return shaped([days.of(day) for day in dates], many)


@functools.lru_cache(maxsize=2)
def the_days(years: int) -> Days:
    return Days(2026, years)


@drawn(BY_DAY)
def when_tasks_fall_due(rng):
    """When tasks on one to three rules of any kind, by the first of them or
    the last, fall due and are done, waiting for a visit or overdue, and what
    they come to in each week, month, quarter or year."""
    days = the_days(14)
    jobs = [Job(rng, days, name) for name in "abc"[: int(rng.integers(1, 4))]]
    start = int(rng.integers(1100, 1700))
    end = start + int(rng.integers(20, 1500))
    if not all(job.weekends for job in jobs):
        start -= max(days.weekday[start] - 4, 0)
    money = discount, rises, _ = of_money(rng)
    kept = {}
    for job in jobs:
        kept[job.task.name] = found = job.walked(start, end)
        yield from _one_task(days, job, found, start, end, money)
    yield from _by_period(rng, days, jobs, kept, start, end, discount, rises)


def _one_task(days: Days, job: Job, found, start: int, end: int, money):
    """When one ``job`` falls due and is done, and what it comes to."""
    discount, rises, net = money
    many = len(found)
    due, done, which = np.array(found, int).reshape(many, 3).T
    ask = functools.cache(
        lambda: job.task.due(
            days.date(start),
            days.date(end),
            discount=discount,
            escalation=rises,
        )
    )
    keys = ["every", "also", "also 2"]
    npv = np.sum(job.price * (1 + net) ** (-(done - start) / YEAR))

    def of(field: str):
        given = getattr(ask(), field)
        if field in ("dates", "done"):
            return numbered(days, given, many)
        if field == "limits":
            given = [keys.index(key) for key in given]
        return shaped(given, many) if np.ndim(given) else given

    for field, right in (
        ("count", many),
        ("dates", due),
        ("done", done),
        ("late", done - due),
        ("on_time", done - due <= job.tolerance),
        ("limits", which),
        ("overdue", many and due[0] < start),
        ("cost", many * job.price),
        ("hours", many * job.hours),
        ("npv", npv),
        ("eac", a_year(npv, net, (end - start + 1) / YEAR)),
    ):
        yield Answer(
            f"Task.due {field}",
            functools.partial(of, field),
            right,
            NUMBER * (job.price if field in ("npv", "eac") else 1.0),
        )


def _by_period(rng, days: Days, jobs, kept, start, end, discount, rises):
    """What the ``jobs`` come to in each calendar period."""
    period = str(rng.choice(PERIODS[1:]))
    first = int(rng.integers(1, 13)) if rng.random() < 0.3 else 1
    starts = np.array(
        [start]
        + [
            day
            for day in range(start + 1, end + 1)
            if (period == "week" and days.weekday[day] == 0)
            or (
                period != "week"
                and days.day[day] == 1
                and (days.month[day] - first)
                % {"month": 1, "quarter": 3, "year": 12}[period]
                == 0
            )
        ]
    )
    net = (1 + discount) / (1 + (rises or 0.0)) - 1
    rows = np.zeros((4, starts.size))
    each = {name: np.zeros(starts.size) for name in kept}
    for job in jobs:
        for _, done, _ in kept[job.task.name]:
            i = np.searchsorted(starts, done, "right") - 1
            worth = job.price * (1 + net) ** (-(done - start) / YEAR)
            rows[:, i] += 1, job.hours, job.price, worth
            each[job.task.name][i] += 1
    ask = functools.cache(
        lambda: work_by_period(
            [job.task for job in jobs],
            period,
            days.date(start),
            days.date(end),
            discount=discount,
            escalation=rises,
            year_start=first,
        )
    )
    many, size = starts.size, NUMBER * max(job.price for job in jobs)
    yield Answer(
        "work_by_period starts",
        lambda: numbered(days, ask().starts, many),
        starts,
        NUMBER,
    )
    yield Answer(
        "work_by_period ends",
        lambda: numbered(days, ask().ends, many),
        np.r_[starts[1:] - 1, end],
        NUMBER,
    )
    for field, right in zip(("count", "hours", "cost", "npv"), rows):
        yield Answer(
            f"work_by_period {field}",
            functools.partial(
                lambda field: shaped(getattr(ask(), field), many), field
            ),
            right,
            size if field == "npv" else NUMBER,
        )
    yield Answer(
        "work_by_period by_task",
        lambda: [ask().by_task[name] for name in each],
        list(each.values()),
        NUMBER,
    )
    npv = rows[3].sum()
    yield Answer(
        "work_by_period total_npv", lambda: ask().total_npv, npv, size
    )
    yield Answer(
        "work_by_period eac",
        lambda: ask().eac,
        a_year(npv, net, (end - start + 1) / YEAR),
        size,
    )


@drawn(f"{BY_DAY}, until what is left is a ten-thousandth, from its average")
def what_a_task_costs_for_ever(rng):
    """What a task on one to three rules costs repeated for ever, in
    today's money, at once and a year."""
    discount, rises, net = of_money(rng)
    while net < 0.045 or discount < 0.01:
        discount, rises, net = of_money(rng)
    rate = float(np.log1p(net))
    days = the_days(int(9.3 / rate) + 12)
    job = Job(rng, days, "a task", ends=False, least=20)
    start = int(rng.integers(1100, 1700))
    if not job.weekends:
        start -= max(days.weekday[start] - 4, 0)
    end = days.size - 800
    done = np.array([each[1] for each in job.walked(start, end)])
    left = np.exp(-rate * (end - start + 0.5) / YEAR)
    # (Those after it come as they do in the last 28 years before it.)
    often = np.sum(done > end - 28 * YEAR) / 28
    npv = job.price * (
        np.sum(np.exp(-rate * (done - start) / YEAR)) + often * left / rate
    )
    ask = functools.cache(
        lambda: job.task.long_run_value(
            days.date(start), discount, escalation=rises
        )
    )
    yield Answer("Task.long_run_value npv", lambda: ask().npv, npv)
    yield Answer("Task.long_run_value eac", lambda: ask().eac, npv * rate)


@drawn("a plan of many kinds of days walked a minute at a time")
def when_tasks_by_use_fall_due(rng):
    """When tasks by running hours, by starts and by the calendar fall due
    and are done, on shifts, rosters, rates, exact runs and shutdowns by a
    rule, and what a meter reads on such a plan: the first limit reached or
    the last, each with an end, counted from when it was done, when it was
    due or the edge of its window, with a limit it may not pass, and dates
    put off, left out and counted again from a restart."""
    chance = random.Random(int(rng.integers(2**32)))
    duty = by_minute.Duty(chance)
    meters = {
        name: by_minute.Meter(
            by_minute.READINGS[name], getattr(duty, name), name == "starts"
        )
        for name in duty.plan.meters()
        # (A start that counts 0.8 is due at no whole number of them.)
        if name == "hours" or duty.weight == 1.0
    }
    minutes = np.sort(rng.integers(duty.read, by_minute.END, 20))
    for name, meter in meters.items():
        right = [meter.at(minute) for minute in minutes]
        yield Answer(
            f"UsageForecast.at {name}",
            functools.partial(
                lambda name: [
                    duty.forecast.at(by_minute.moment(int(minute)))[name]
                    for minute in minutes
                ],
                name,
            ),
            right,
            rounding(right),
        )
    for _ in range(12):
        yield from _by_use(rng, chance, duty, meters)


def _by_use(rng, chance, duty, meters):
    made, asked = by_minute.task(
        chance, meters, at_stops=chance.random() < 0.5
    )
    found = by_minute.walk(*asked)
    many, met = len(found), asked[-1]
    changes = {} if met is None else met.asked()
    due, done, which, at, inside, past = (
        np.array(found, float).reshape(many, 6).T
    )
    discount, rises, net = of_money(rng)
    price = float(rng.integers(1, 5000))
    task = dataclasses.replace(made, cost=price)
    ask = functools.cache(
        lambda: task.due(
            by_minute.date(0),
            by_minute.date(by_minute.DAYS - 1),
            usage=duty.forecast,
            discount=discount,
            escalation=rises,
            **changes,
        )
    )
    keys = ["every", "also", "also 2", "also 3"]

    def overdue(times):
        """Those before the first day, only said to be before it."""
        return np.where(np.asarray(times) < 0, -1.0, times)

    def of(field: str):
        given = getattr(ask(), field)
        if field in ("dates", "done"):
            given = [(day - by_minute.START.date()).days for day in given]
        if field == "limits":
            given = [keys.index(key) for key in given]
        if field == "moments":
            given = [(t - by_minute.START).total_seconds() / 60 for t in given]
        return overdue(shaped(given, many)) if np.ndim(given) else given

    worth = (1 + net) ** (-done / YEAR)
    for field, right in (
        ("count", many),
        ("dates", overdue(due)),
        ("done", done),
        ("limits", which),
        ("moments", overdue(at)),
        ("on_time", inside),
        ("past_limit", past),
        ("npv", price * worth.sum()),
    ):
        yield Answer(
            f"Task.due {field}",
            functools.partial(of, field),
            right,
            {"npv": NUMBER * price, "moments": 0.01}.get(field, NUMBER),
        )
