"""A site's year walked a quarter of an hour at a time, with nothing of
RePyability's: what its clock reads, summer time and all, when equipment
runs by it, what its meters read, and when they get to a reading.

A ``Site`` is the clock. ``Working`` lays shifts, rates and shutdowns given
by that clock on the real quarters of an hour, and a ``Gauge`` adds one
meter up over them. Real time is counted in quarters from the start of the
walk; every zone's changes, and every time given here, fall on one.
"""

import functools
import math
from datetime import date, datetime, time, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np

#: The first day of the year walked, and the days before it and in all.
FIRST, BEFORE, DAYS = date(2027, 1, 1), 47, 460
#: The quarters of an hour in a day of 24.
DAY = 96
QUARTER = timedelta(minutes=15)
WALKED = datetime.combine(FIRST, time()) - timedelta(days=BEFORE)

#: Zones whose clocks change in the night, by half an hour, at midnight (so
#: that a day starts at 01:00, or has two midnights), and none.
ZONES = (
    "Europe/London",
    "America/New_York",
    "Australia/Sydney",
    "Australia/Lord_Howe",
    "America/Santiago",
    "Africa/Cairo",
    "America/Havana",
    None,
)


@functools.lru_cache(maxsize=None)
class Site:
    """The clock of a site in ``zone`` (None: one that never changes)."""

    def __init__(self, zone: Optional[str]):
        self.zone = zone
        self.utc = WALKED.replace(tzinfo=timezone.utc)
        there = timezone.utc if zone is None else ZoneInfo(zone)
        reads = [
            (self.utc + k * QUARTER).astimezone(there).replace(tzinfo=None)
            for k in range(DAYS * DAY)
        ]
        #: What the clock reads as each real quarter starts, in quarters.
        self.clock = np.array([(at - WALKED) // QUARTER for at in reads])
        self.reached = np.maximum.accumulate(self.clock)
        #: The quarters it does not go straight on after.
        self.changes = np.flatnonzero(np.diff(self.clock) != 1) + 1

    def when(self, day, quarter=0):
        """The real quarter at which a ``quarter`` of a ``day`` comes: the
        first at which the clock reads that or later, so the end of the gap
        for a time that is skipped and the first of two alike."""
        reads = (BEFORE + np.asarray(day)) * DAY + quarter
        return np.searchsorted(self.reached, reads)

    def real(self, moment: Optional[datetime]) -> float:
        """A moment given back, in real quarters (-1 for none)."""
        if moment is None:
            return -1.0
        if moment.tzinfo is None:
            assert self.zone is None
            moment = moment.replace(tzinfo=timezone.utc)
        return (moment - self.utc) / QUARTER

    def real_of(self, said: datetime) -> int:
        """The real quarter of a time by the clock, as a user gives it."""
        return int(
            self.when(0, (said - datetime.combine(FIRST, time())) // QUARTER)
        )

    def instant(self, real: float) -> datetime:
        """A real quarter as a moment with a zone (UTC), or with none where
        the site has none."""
        moment = self.utc + real * QUARTER
        return moment if self.zone else moment.replace(tzinfo=None)


def said(day: int, quarter: int = 0) -> datetime:
    """A time by the clock, as a user gives it."""
    return (
        datetime.combine(FIRST, time())
        + day * DAY * QUARTER
        + (quarter * QUARTER)
    )


def day_of(day: int) -> date:
    return FIRST + timedelta(days=int(day))


def period_starts(period: str, year_start: int = 1) -> List[int]:
    """The days of the walk on which a day, a week, a month, a quarter or a
    year starts, read off the calendar."""
    starts = []
    for day in range(-BEFORE, DAYS - BEFORE):
        at = day_of(day)
        months = {"month": 1, "quarter": 3, "year": 12}
        if period == "day":
            new = True
        elif period == "week":
            new = at.weekday() == 0
        else:
            new = at.day == 1 and (at.month - year_start) % months[period] == 0
        if new:
            starts.append(day)
    return starts


class Working:
    """What runs in each real quarter of a site's year: its ``hours``, the
    ``starts`` as it begins, and any other meter's amount."""

    def __init__(self, site: Site):
        self.site = site
        self.added: Dict[str, np.ndarray] = {}
        self.off = np.zeros(site.clock.size, bool)

    def shut(self, start, stop) -> None:
        """Nothing runs from one real quarter to another."""
        self.off[start:stop] = True

    def runs(self, runs, share: float) -> None:
        """Lays ``runs``, real quarters from start to stop, outside the
        shutdowns: ``share`` of each hour, and of each start (that of a run
        coming back from a shutdown too)."""
        hours = self.added.setdefault("hours", np.zeros(self.off.size))
        starts = self.added.setdefault("starts", np.zeros(self.off.size))
        for start, stop in runs:
            on = ~self.off[start:stop]
            hours[start:stop][on] += share / 4
            begins = on & ~np.r_[False, on[:-1]]
            starts[start:stop][begins] += share

    def rate(self, meter: str, amount: float, per: str, share: float) -> None:
        """Lays a rate: ``amount`` of a ``meter`` in each period, spread
        evenly over the real time in it, but nothing in a shutdown."""
        found = self.added.setdefault(meter, np.zeros(self.off.size))
        if per == "hour":
            each = np.full(self.off.size, amount / 4)
        else:
            each = np.zeros(self.off.size)
            edges = self.site.when(np.array(period_starts(per)))
            for start, stop in zip(edges, edges[1:]):
                each[start:stop] = amount / (stop - start)
        found += np.where(self.off, 0.0, each * share)

    def gauge(self, meter: str, read: float, at: float) -> "Gauge":
        """The meter, which reads ``read`` at the real quarter ``at``."""
        gauge = Gauge(self.added[meter], meter in ("starts", "cycles"))
        gauge.base = read - gauge.at(at)
        return gauge


class Gauge:
    """What a meter reads at any time, and when it gets to a reading. One
    that ``jumps`` adds all of a quarter's as it starts."""

    def __init__(self, added: np.ndarray, jumps: bool):
        self.jumps, self.base, self.added = jumps, 0.0, added
        self.sum = np.r_[0.0, np.cumsum(added)]

    def at(self, real, before: bool = False):
        """What it reads at a real quarter: with ``before``, as it is about
        to come."""
        real = np.asarray(real, float)
        if not self.jumps:
            grid = np.arange(self.sum.size)
            return self.base + np.interp(real, grid, self.sum)
        whole = np.ceil(real) if before else np.floor(real) + 1
        return self.base + self.sum[whole.astype(int)]

    def ran(self, start: int, stop: int) -> float:
        """What it adds from one real quarter to another, both whole, to the
        last digit: two readings' difference is only as good as the larger
        of them."""
        more = int(self.jumps)
        return math.fsum(self.added[start + more : stop + more])

    def reaches(self, reading: float) -> float:
        """The first real quarter at which it reads that."""
        need = reading - self.base
        k = int(np.searchsorted(self.sum, need - 1e-9))
        if k in (0, self.sum.size):
            return 0.0 if k == 0 else float("inf")
        if self.jumps:
            return float(k - 1)
        low, high = self.sum[k - 1 : k + 1]
        return k - 1 + min((need - low) / (high - low), 1.0)
