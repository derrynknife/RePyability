"""A unit that is replaced by a new one whenever it fails, in no time, and is
tended at given times: replaced, inspected for a warning, or serviced. Its
failures and replacements are added up over all the units put in, each from
its ``Life``'s own formulas, with nothing of RePyability's.

The time it runs is cut into cells, with an edge at every time that
matters. Those that fail in a cell are taken as put in evenly through it,
and the cells are cut finer (``finer``) until the answer has settled.
"""

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import special

from repyability.tests.accuracy.lives import Life

#: Two points of each half of a cell, which stand for all of it.
POINTS = (np.arange(2)[:, None] + 0.5 + np.r_[-0.5, 0.5] / math.sqrt(3)) / 2


def failed_so_far(life: Life, t) -> np.ndarray:
    """The integral of ``life.failed`` from 0 to ``t``, of a life with none
    dead on arrival: at each time past the offset, that times the share
    failed, less the lives of those that have (in closed form)."""
    x = np.maximum(np.asarray(t, float) - life.offset, 0.0)
    total = np.zeros(x.shape)
    with np.errstate(divide="ignore"):
        for share, kind, a, b in life.modes:
            if kind == "weibull":
                z = (x / a) ** b
                failed = -np.expm1(-z)
                lived = a * special.gamma(1 + 1 / b)
                lived *= special.gammainc(1 + 1 / b, z)
            elif kind == "gamma":
                failed = special.gammainc(a, b * x)
                lived = a / b * special.gammainc(a + 1, b * x)
            else:
                z = (np.log(x) - a) / b
                failed = special.ndtr(z)
                lived = math.exp(a + b * b / 2) * special.ndtr(z - b)
            total += share * (x * failed - lived)
    return life.later * total


def edges(times: Sequence[float], until: float, step: float) -> np.ndarray:
    """The cells' edges up to ``until``: every one of ``times``, and no two
    further apart than ``step``."""
    marks = np.unique(np.r_[0.0, np.asarray(times, float), until])
    marks = marks[(marks >= 0) & (marks <= until)]
    kept = np.r_[True, np.diff(marks) > 1e-9 * until]
    marks = marks[kept]
    marks[-1] = until
    pieces = [
        np.linspace(a, b, int(np.ceil((b - a) / step)) + 1)[:-1]
        for a, b in zip(marks, marks[1:])
    ]
    return np.r_[np.concatenate(pieces), until]


def finer(at: np.ndarray, times: int) -> np.ndarray:
    """Each cell cut into so many ``times`` as many."""
    if times == 1:
        return at
    share = np.arange(times) / times
    fine = at[:-1, None] + np.diff(at)[:, None] * share
    return np.r_[fine.ravel(), at[-1]]


def places(at: np.ndarray, times: Sequence[float]) -> np.ndarray:
    """Which of the edges ``at`` the ``times`` are at."""
    times = np.asarray(times, float)
    found = np.clip(np.searchsorted(at, times), 1, at.size - 1)
    found -= times - at[found - 1] < at[found] - times
    assert np.allclose(at[found], times, rtol=0, atol=1e-7 * at[-1])
    return found


@dataclass(frozen=True)
class Service:
    """What a service does to a unit. It takes away some of its age: all but
    ``keeps`` of it, or of what it gained since the last one (``gained``),
    or all past ``to_age``; or it puts off the time when the unit, ``late``
    after its last service, fails ``ratio`` times as often. It had run
    ``since`` its last at the start. Its failures are repaired ``in_place``,
    or new units put in."""

    keeps: float = 1.0
    gained: bool = False
    to_age: Optional[float] = None
    ratio: float = 1.0
    late: float = np.inf
    since: float = 0.0
    in_place: bool = False


class Tended:
    """A unit, ``age`` old at the start and working, or put in then if that
    is 0, on cells with edges ``at``; at some of these, by their numbers, it
    is ``replaced``, ``inspected`` (what ``warns`` that long before it fails
    is found with the chance ``finds``, and the unit replaced; the cells must
    then go on for as long past the last inspection), or ``serviced`` with an
    effect ``does``."""

    def __init__(
        self,
        life: Life,
        age: float,
        at: np.ndarray,
        replaced: Sequence[int] = (),
        inspected: Sequence[int] = (),
        serviced: Sequence[int] = (),
        warns: float = 0.0,
        finds: float = 1.0,
        does: Optional[Service] = None,
    ):
        self.dead, self.age, self.at = life.dead, age, at
        # Those that are not dead on arrival.
        self.life = Life(
            life.modes, life.offset, 0.0, life.never / (1 - life.dead)
        )
        self.n = at.size - 1
        self.replaced, self.inspected = set(replaced), set(inspected)
        self.serviced = sorted(set(serviced))
        self.warns, self.finds, self.does = warns, finds, does

    # -- one unit --------------------------------------------------------

    def hazards(self, y: float, i: int, stop: int, first: bool = False):
        """How much the hazard of a unit put in at ``y``, in cell ``i``, adds
        up to in each cell from there to ``stop`` (of the ``first`` unit, up
        at its age at the start)."""
        does = self.does or Service()
        start = self.at[i:stop].copy()
        start[0] = y
        age = self.age if first else 0.0
        ages = age + start - y
        since = (does.since if first else 0.0) + start - y
        last = age - since[0] if first else 0.0
        for k in self.serviced:
            m = k - i
            if m >= start.size or m < 0 or (m == 0 and not first):
                continue
            before = ages[m]
            if does.to_age is not None:
                after = does.to_age
            elif does.gained:
                after = last + does.keeps * (before - last)
            else:
                after = does.keeps * before
            ages[m:] += after - before
            since[m:] -= since[m]
            last = after
        ends = ages + self.at[i + 1 : stop + 1] - start
        found = self._between(ages, ends)
        if does.ratio != 1.0:
            overdue = np.clip(ages + does.late - since, ages, ends)
            found += (does.ratio - 1) * self._between(overdue, ends)
        return found

    def _between(self, low, high):
        """How much the life's hazard adds up to between two ages."""
        life = self.life
        lasts, later, by = life.lasts(low), life.lasts(high), life.failed(low)
        with np.errstate(divide="ignore", invalid="ignore"):
            # (From the smaller chances of the two, which keep their digits.)
            gone = np.where(by < 0.5, life.failed(high) - by, lasts - later)
            few = gone / lasts
            more = life.log_lasts(low) - life.log_lasts(high)
            return np.where(few < 0.5, -np.log1p(-np.minimum(few, 0.5)), more)

    def gone(self, y: float, i: int, stop: int, first: bool = False):
        """The chance that a unit put in at ``y``, in cell ``i``, has failed
        by each edge from the next on to ``stop``."""
        if self.serviced or (self.does and self.does.ratio != 1.0):
            adds = self.hazards(y, i, stop, first)
            with np.errstate(invalid="ignore"):
                return -np.expm1(-np.cumsum(adds))
        on = self.at[i + 1 : stop + 1] - y
        if not first or not self.age:
            return self.life.failed(on)
        left = float(self.life.lasts(self.age))
        by = float(self.life.failed(self.age))
        return (self.life.failed(self.age + on) - by) / left

    def gone_evenly(self, i: int, stop: int) -> np.ndarray:
        """The same of units put in evenly through cell ``i``."""
        low, high = self.at[i], self.at[i + 1]
        if self.serviced or (self.does and self.does.ratio != 1.0):
            points = low + POINTS.ravel() * (high - low)
            weights = np.full(points.size, 1 / points.size)
            if self.life.offset:
                points, weights = self._closing_in(low, high)
            each = [self.gone(y, i, stop) for y in points]
            # (Close to the end of a cell a density may have no bound.)
            each = weights @ np.array(each)
            each[0] = failed_so_far(self.life, high - low) / (high - low)
            return each
        on = self.at[i + 1 : stop + 1]
        by = failed_so_far(self.life, on - low)
        by[1:] -= failed_so_far(self.life, on[1:] - high)
        return by / (high - low)

    def _closing_in(self, low: float, high: float):
        """Points from ``low`` to ``high``, and their weights, for units put
        in evenly between them whose life is guaranteed for a time: apart at
        those of which the time is up just at one of the edges, and closer
        together before each, as many may fail in the first moments after."""
        up = self.at - self.life.offset
        ends = np.unique(np.r_[low, up[(up > low) & (up < high)], high])
        x, w = np.polynomial.legendre.leggauss(8)
        x, w = (1 + x) / 2, w / 2
        wide = np.diff(ends)[:, None]
        points = ends[1:, None] - wide * x**4
        weights = wide * 4 * x**3 * w / (high - low)
        return points.ravel(), weights.ravel()

    def in_place(self, stop: Optional[int] = None) -> "Found":
        """What becomes of it up to the edge ``stop`` where each failure is
        repaired at once and leaves it as old as it was: failures that come
        at random, at its hazard."""
        stop = self.n if stop is None else stop
        fails = self.hazards(0.0, 0, stop, True)
        nothing = np.zeros(stop)
        none = np.exp(-np.r_[0.0, np.cumsum(fails)])
        # (New at the start and dead on arrival, it is repaired and works.)
        none *= 1.0 if self.age else 1 - self.dead
        return Found(fails, nothing, np.zeros((1, 1)), none, none)

    # -- all of them -----------------------------------------------------

    def _on(self, states: int, failed: int) -> np.ndarray:
        """Where those with each number of failures counted (columns) are
        (rows, the last standing for more) once a unit that works is put in:
        ``failed`` more, and one more for each that is dead on arrival."""
        moved = np.zeros((states, states))
        for now in range(states):
            left = 1.0
            for then in range(min(now + failed, states - 1), states - 1):
                moved[then, now] = left * (1 - self.dead)
                left *= self.dead
            moved[-1, now] += left
        return moved

    def followed(
        self,
        begin: int = 0,
        stop: Optional[int] = None,
        counts=(0, 0),
        dated: Optional[Sequence[int]] = None,
    ) -> "Found":
        """What becomes of it up to the edge ``stop``. From ``begin`` on its
        failures and planned replacements are counted, up to so many of
        each (the last standing for that and more); of the replacements,
        those at the edges ``dated``, if given."""
        stop = self.n if stop is None else stop
        # What fails later may show before then.
        far = stop
        if self.inspected:
            far = int(np.searchsorted(self.at, self.at[stop] + self.warns))
            far = min(far, self.n)
        states = tuple(most + 1 for most in counts)
        doomed = np.zeros((*states, far))
        here = np.zeros(states)  # those in place, that may never fail
        fails, planned = np.zeros((2, stop + 1))
        none = np.ones(stop + 1)
        then = none.copy()  # once what is done there is

        after_one, after_none = (self._on(states[0], k) for k in (1, 0))

        def put_in(amount, y, i, first=False):
            by = self.gone(y, i, far, first)
            doomed[..., i:] += amount[..., None] * np.diff(by, prepend=0.0)

        for i in range(stop + 1):
            if i > begin:
                none[i] = here[0].sum()
            if i == begin:
                here, doomed = _merged(here), _merged(doomed)
            if i == 0:
                here[0, 0] = 1.0
                if not self.age:
                    here = after_none @ here
                    none[0] = here[0].sum()
                if stop:
                    put_in(here, 0.0, 0, True)
            tended = i in self.replaced or i in self.inspected
            counted = dated is None or i in dated
            if tended and (i < stop or (dated is not None and counted)):
                if i in self.replaced:
                    out = here
                    here, doomed = np.zeros(states), np.zeros_like(doomed)
                else:
                    middle = (self.at[i:far] + self.at[i + 1 : far + 1]) / 2
                    shows = middle - self.warns <= self.at[i]
                    out = self.finds * doomed[..., i:][..., shows].sum(-1)
                    doomed[..., i:] *= np.where(shows, 1 - self.finds, 1.0)
                    here = here - out
                planned[i] = out.sum()
                one_more = out.copy()
                if counted:
                    one_more[:, 1:] = out[:, :-1]
                    one_more[:, 0] = 0.0
                    one_more[:, -1] += out[:, -1]
                now = one_more if i == stop else after_none @ one_more
                here = here + now
                if i < stop:
                    put_in(now, self.at[i], i)
            then[i] = here[0].sum()
            if i == stop:
                break
            # Units put in evenly through the cell: the share of them that
            # fail before its end, and by each later one.
            by = self.gone_evenly(i, max(far, i + 1))
            again = float(by[0])
            ends = doomed[..., i].copy()
            out = np.linalg.solve(np.eye(states[0]) - again * after_one, ends)
            now = after_one @ out
            fails[i] = out.sum() / (1 - self.dead)
            here = here - out + now
            if i + 1 < far:
                doomed[..., i + 1 :] += now[..., None] * np.diff(by)
        return Found(fails[:-1], planned[:-1], here, none, then)

    # -- some of them, played --------------------------------------------

    def played(self, rng, runs: int):
        """So many units and those after them, played by chance: ``(run,
        time)`` of each failure as it runs, and ``(run, edge)`` of each
        unit put in dead on arrival, at the start or as another is
        replaced, and of each planned replacement, as arrays."""
        life, does = self.life, self.does or Service()
        # The hazard added up by an age, and the age by which it adds up so.
        ages = np.r_[0.0, np.geomspace(1e-9, 1e4, 60_000)] * life.mean
        ages = np.unique(np.r_[ages, life.offset + ages])
        added = np.r_[0.0, np.cumsum(self._between(ages[:-1], ages[1:]))]
        rises = np.diff(added) > 0
        kept = np.isfinite(added) & (np.r_[True, rises] | np.r_[rises, False])
        ages, added = ages[kept], added[kept]

        def adds(age):
            return np.interp(age, ages, added)

        def by(total):
            at = np.interp(total, added, ages)
            return np.where(total > added[-1], np.inf, at)

        def lost(which, edge):
            """Those of new units that never work, each a failure."""
            many = rng.geometric(1 - self.dead, which.size) - 1
            return np.repeat(which, many), np.full(many.sum(), edge)

        everyone = np.arange(runs)
        age = np.full(runs, float(self.age))
        since = np.full(runs, float(does.since))
        last = age - since
        left = rng.exponential(size=runs)
        fails, planned = [], []
        in_place = does.in_place
        dead = [] if self.age or in_place else [lost(everyone, 0)]
        if in_place and not self.age:
            once = everyone[rng.random(runs) < self.dead]
            dead = [(once, np.zeros(once.size))]
        now = 0.0
        marks = sorted({*self.replaced, *self.inspected, *self.serviced})
        for edge in [*marks, self.n]:
            until = self.at[edge]
            at = np.full(runs, now)
            who = everyone
            while who.size:
                # How long until it fails: in time, and then overdue.
                rest = until - at[who]
                soon = np.maximum(does.late - since[who], 0.0)
                here = adds(age[who])
                first = adds(age[who] + soon) - here
                wait = by(here + left[who]) - age[who]
                if does.ratio != 1.0:
                    over = (left[who] - first) / does.ratio
                    late = by(here + first + np.maximum(over, 0)) - age[who]
                    wait = np.where(left[who] <= first, wait, late)
                ends = wait <= rest
                ran = np.where(ends, wait, rest)
                part = np.minimum(soon, ran)
                spent = adds(age[who] + part) - here
                more = adds(age[who] + ran) - adds(age[who] + part)
                left[who] -= spent + does.ratio * more
                at[who] += ran
                age[who] += ran
                since[who] += ran
                who = who[ends]
                left[who] = rng.exponential(size=who.size)
                if not in_place:
                    age[who] = since[who] = last[who] = 0.0
                    more, _ = lost(who, edge)
                    fails.append((more, at[more]))
                fails.append((who, at[who].copy()))
            now = until
            if edge in self.inspected:
                fail = by(adds(age) + left) - age <= self.warns
                found = everyone[fail & (rng.random(runs) < self.finds)]
            elif edge in self.replaced:
                found = everyone
            else:
                found = everyone[:0]
            if found.size:
                planned.append((found, np.full(found.size, edge)))
                age[found] = since[found] = last[found] = 0.0
                left[found] = rng.exponential(size=found.size)
                dead.append(lost(found, edge))
            if edge in self.serviced:
                if does.to_age is not None:
                    age[:] = does.to_age
                elif does.gained:
                    age = last + does.keeps * (age - last)
                else:
                    age = does.keeps * age
                last, since = age.copy(), np.zeros(runs)
        none = [(everyone[:0], np.zeros(0))]
        run, time = map(np.concatenate, zip(*none, *fails))
        at_edges = []
        for some in (dead, planned):
            who, edge = map(np.concatenate, zip(*none, *some))
            at_edges.append((who.astype(int), edge.astype(int)))
        return (run.astype(int), time), *at_edges


def _merged(amount: np.ndarray) -> np.ndarray:
    """All of them as if nothing had been counted yet."""
    found = np.zeros_like(amount)
    found[0, 0] = amount.sum(axis=(0, 1))
    return found


@dataclass(frozen=True)
class Found:
    """What became of it: the expected failures in each cell, but those of
    units put in dead on arrival, at the start or as another is replaced;
    the planned replacements at its start; the chance of each count at the
    end; and that of no failure counted before each edge (with counts kept
    to one or more; at the start, of the unit's not being dead on
    arrival), before what is done there and then after."""

    fails: np.ndarray
    planned: np.ndarray
    counts: np.ndarray
    none: np.ndarray
    then: np.ndarray
