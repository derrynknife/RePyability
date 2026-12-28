"""A unit whose planned maintenance, at an operating age, restores it only
partly (a ``"preventive"`` spec's ``"restoration"`` or ``"restore_to"``
under age replacement), and which a failure renews.

**The reduction.** A task falls each time the unit has worked ``I`` since it
was last put back. So one that has come through ``n`` tasks since it was
renewed has worked exactly ``I`` before each, and is at a virtual age that
does not depend on chance (``virtual_ages``): ``n q I`` by Kijima I, ``q (v +
I)`` from the ``v`` before by Kijima II, or the age it is restored to; and 0
after the task that replaces it (``"replace_every"``). From one failure to the
next the unit goes through *phases*, one after another, each from a known
virtual age ``v_n`` to ``v_n + I``. Its ``n``-th life goes on past ``x`` with
the chance ``R(v_n + x) / R(v_n)``, whatever came before, so it comes to phase
``n`` with the chance ``S_n``, the product of ``R(v_j + I) / R(v_j)`` over the
phases before, and fails in it by ``x`` with the chance ``S_n (1 - R(v_n + x)
/ R(v_n))``. A failure renews it: the failures are a renewal process, of one
life made of these pieces (proved in ``docs/proofs/lean``,
``PartialMaintenance``).

**The long run** is one cycle's (``cycle``), from new to a failure or to the
task that replaces it.

**Over time** (``Served``) the unit is a plain one, whose life is the time
from when it is put in to its first failure, the tasks before it among it.
As under age replacement (``_point_availability``, ``_on_schedule``), what
starts at a time that is known, but for how long the tasks take, is followed
by itself: the first unit's phases (``ChainDips``), its failure in each and
the repair of that, and the tasks of the unit then put in, each phase's worked
out for a unit of its age (``_on_schedule.own``). The units after those are on
the grid, and so are the phases that start at times too spread to need more or
that few units come to.

**Its spares** are those of a unit of that life (``to_first_failure``), used
at its failures and at the tasks that replace it.
"""

import math
from functools import cache, cached_property
from typing import Any, Callable, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd import _on_schedule
from repyability.rbd._common import _cdf_from
from repyability.rbd._durations import Time
from repyability.rbd._mean_lifetime import _integrals, model_knots
from repyability.rbd._measures import density_from
from repyability.rbd._model_utils import dead_apart, from_age
from repyability.rbd._point_availability import (
    ChainDips,
    Spans,
    _atom_lattice,
    _bends,
    _capped,
    _cells,
    _ended,
    _lasting,
    _lattice,
    _points,
    _read,
    _running,
    _Spectra,
)
from repyability.rbd._point_availability import knots as point_knots
from repyability.utils.vectors import just_after, since_dates

#: The first so many phases of a cycle are summed one by one. Later ones differ
#: so little from the next that their sum is an integral over their number,
#: to about one over the square of it: each run of them, twice as long as the
#: one before, in so many parts of so many (Gauss's) points.
_ONE_BY_ONE, _PARTS = 2**12, 64
_AT, _WEIGHTS = np.polynomial.legendre.leggauss(6)
#: The integrals from a part's start to each of those points, by the values at
#: them.
_UP_TO = np.array(
    [
        np.polynomial.polynomial.polyval(_AT, c)
        - np.polynomial.polynomial.polyval(-1.0, c)
        for c in (
            np.polynomial.polynomial.polyint(row)
            for row in np.linalg.inv(np.vander(_AT, increasing=True)).T
        )
    ]
).T
#: A cycle's sums are ended by twice as many phases that add no more than
#: this part of them; or by a chance of coming to them that is none.
_LAST, _NONE = 1e-12, 1e-16
#: A run that adds as much as this part of the one before it, however late, is
#: of a cycle with no mean.
_NO_LESS, _LATE = 1.0 - 1e-6, 2.0**64
#: Virtual ages this part of themselves apart are the same.
_SAME = 1e-13
#: The most phases before a unit's first failure that are followed by
#: themselves over time, and the least chance of coming to one that is.
_FOLLOWED, _FEW = 48, 1e-6
#: The most phases before a failure that its spares are counted over.
_MOST_PHASES = 2**17
#: The virtual age past which a unit is no older.
_OLDEST = 1e200


class Tasks(NamedTuple):
    """How a unit's planned tasks leave it: one falls each time it has worked
    ``interval`` since the last, and restores it by the rule ``kijima`` with
    the factor (or to the age) ``q``, but for each ``every``-th since it was
    renewed, which replaces it (see ``_events._Restoration``)."""

    interval: float
    kijima: str
    q: float
    every: Optional[int] = None

    def virtual_ages(self, n: Any) -> np.ndarray:
        """The virtual age at the start of the ``n``-th phase since a failure
        (of each of several), the first being 0."""
        n = np.asarray(n, dtype=float)
        if self.every is not None:
            n = n % self.every
        if self.kijima == "to_age":
            return np.where(n > 0.0, self.q, 0.0)
        if self.kijima == "kijima1" or self.q == 1.0:
            return np.minimum(n * (self.q * self.interval), _OLDEST)
        # q + q ** 2 + ... + q ** n
        with np.errstate(over="ignore"):
            powers = np.expm1(n * math.log(self.q)) / (self.q - 1.0)
        return np.minimum(self.q * powers * self.interval, _OLDEST)


def reached(life, tasks: Tasks, phases: int) -> np.ndarray:
    """The chances that a unit of ``life``, live as it is put in, comes to its
    first phase, to the next, ..., of so many ``phases`` or until none
    does."""
    live, _ = dead_apart(life)
    out, last = np.ones(1), min(phases, 64)
    while True:
        ages = tasks.virtual_ages(np.arange(len(out) - 1, last))
        works, _ = from_age(live, ages, ages + tasks.interval)
        out = np.append(out, out[-1] * np.cumprod(works))
        some = int(np.sum(out > _NONE))
        if last == phases or some < len(out):
            return out[: some + 1]
        last = min(2 * last, phases)


class Cycle(NamedTuple):
    """A cycle of a unit's phases, from new to its failure or to the task that
    replaces it, in its operating time: ``up`` its mean length, ``failures``
    the chance that it ends in one, ``tasks`` its mean number of tasks, and
    ``replaced`` the chance that it ends in the one that replaces the unit."""

    up: float
    failures: float
    tasks: float
    replaced: float


def cycle(life, tasks: Tasks) -> Cycle:
    """The mean cycle of a unit of ``life`` that ``tasks`` maintain (see the
    module's notes).

    A unit that may, from some task on, never fail again comes to that in the
    end, for good, and one whose time to a failure has no finite mean spends
    all but none of its time in ever longer ones: its cycle is then from one
    task to the next."""
    every, interval = tasks.every, tasks.interval
    for_good = Cycle(interval, 0.0, 1.0, 0.0)
    knots = model_knots(life)
    live, _ = dead_apart(life)
    up = failures = done = 0.0
    reach, first, last = 1.0, 0, 1
    added, risen = math.inf, 0.0
    while True:
        # The phases from ``first`` up to ``last``, twice as many each time.
        run = _run(life, tasks, first, last, knots)
        up_by, reached = reach * run.up, reach * run.reach
        up += up_by
        failures += reach * run.failures
        done += reach * run.tasks
        reach = reached
        if last == every or reach <= _NONE:
            break
        if every is None:
            ages = tasks.virtual_ages(np.array([last, 2.0 * last]))
            if abs(ages[1] - ages[0]) <= _SAME * ages[0]:
                # From here on each phase is as the one before.
                works, fails = from_age(live, ages[:1], ages[:1] + interval)
                if not fails[0] > 0.0:
                    return for_good
                mean = _mean_times(life, ages[:1], interval, knots)[0]
                up += reach * mean / fails[0]
                done += reach * works[0] / fails[0]
                break
            older = tasks.kijima == "kijima1" or tasks.q >= 1.0
            begun = older and from_age(live, 0.0, ages[0])[1] > 0.0
            if begun and run.risk <= min(0.75 * risen, _LAST):
                # Ever older, and ever less likely to fail: with the chance
                # ``reach``, never.
                return for_good
            if last > _LATE and up_by >= _NO_LESS * added:
                return for_good
            if up_by <= _LAST * up and up_by <= 0.75 * added:
                break
        added, risen = up_by, run.risk
        first, last = last, 2 * last if every is None else min(2 * last, every)
    if every is None:
        return Cycle(float(up), 1.0, float(done), 0.0)
    replaced = float(reach) if last == every else 0.0
    return Cycle(float(up), float(failures), float(done), replaced)


class _Run(NamedTuple):
    """Some phases one after another, of a unit that starts the first: the
    mean time that it works in them, the chance that it fails in one, the mean
    number of them it comes through, and the chance that it does all; and the
    hazard over them (``risk``)."""

    up: float
    failures: float
    tasks: float
    reach: float
    risk: float


def _run(life, tasks: Tasks, first: int, last: int, knots) -> _Run:
    """The phases from the ``first`` up to the ``last`` (not in it)."""
    if first < _ONE_BY_ONE:
        n = np.arange(first, last, dtype=float)
        weights = np.ones(len(n))
    else:
        edges = np.linspace(first - 0.5, last - 0.5, _PARTS + 1)
        half = 0.5 * np.diff(edges)[:, None]
        n = (edges[:-1, None] + half * (1.0 + _AT)).ravel()
        weights = (half * _WEIGHTS).ravel()
    ages = tasks.virtual_ages(n)
    interval = tasks.interval
    works, fails = from_age(life, ages, ages + interval, new=ages == 0.0)
    with np.errstate(divide="ignore"):
        risk = np.where(fails < 0.5, -np.log1p(-fails), -np.log(works))
    if first < _ONE_BY_ONE:
        by_then = np.append(0.0, np.cumsum(risk))
        before, total = by_then[:-1], float(by_then[-1])
    else:
        by_part = (risk * weights).reshape(_PARTS, -1).sum(axis=1)
        by_then = np.append(0.0, np.cumsum(by_part))
        total = float(by_then[-1])
        within = half * (risk.reshape(_PARTS, -1) @ _UP_TO.T)
        # (Those before the ``n``-th: up to half a phase before it.)
        before = (by_then[:-1, None] + within).ravel() - 0.5 * risk
    starts = np.exp(-before) * weights
    up = _mean_times(life, ages, interval, knots)
    return _Run(
        float(starts @ up),
        float(starts @ fails),
        float(starts @ works),
        math.exp(-total),
        total,
    )


def _mean_times(
    life, ages: np.ndarray, interval: float, knots: np.ndarray
) -> np.ndarray:
    """The mean time that a unit works in a phase of ``interval`` from each of
    its virtual ``ages``: the integral of the chance that it still does, cut at
    the ``life``'s ``knots``."""
    first = np.searchsorted(knots, ages, side="right")
    stop = np.searchsorted(knots, ages + interval, side="left")
    count = np.maximum(stop - first, 0)
    phase = np.repeat(np.arange(len(ages)), count)
    order = np.arange(len(phase)) - np.repeat(np.cumsum(count) - count, count)
    since = knots[first[phase] + order] - ages[phase]
    # The phases one after another, each on a length of 1.
    n = np.arange(len(ages) + 1.0)
    edges = np.unique(np.concatenate([n, phase + since / interval]))

    def works(y: np.ndarray) -> np.ndarray:
        k = np.minimum(y.astype(int), len(ages) - 1)
        later = ages[k] + (y - k) * interval
        return from_age(life, ages[k], later, new=ages[k] == 0.0)[0]

    pieces = _integrals(works, edges, what="the mean time to a failure")
    each = np.minimum(edges[:-1].astype(int), len(ages) - 1)
    return interval * np.bincount(each, pieces, len(ages))


class InPhases:
    """The time to the first failure of a unit of ``life``, live as it is put
    in, whose phases each start at one of ``starts`` and are of virtual ages
    from ``ages`` on, each of ``interval`` and come to with one of the chances
    ``reach``."""

    def __init__(self, life, interval: float, starts, ages, reach):
        self.life, self.interval = life, float(interval)
        self.starts, self.ages = starts, ages
        self.reach = reach[: len(ages)]
        fails = from_age(life, ages, ages + interval)[1]
        self._before = np.append(0.0, np.cumsum(self.reach * fails))

    @cached_property
    def knots(self) -> np.ndarray:
        """Where it may bend."""
        out = [self.starts, self.starts + self.interval]
        for knot in point_knots(self.life):
            inside = (self.ages < knot) & (knot < self.ages + self.interval)
            out.append(self.starts[inside] + (knot - self.ages[inside]))
        return np.unique(np.concatenate(out))

    def _in_phase(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The phase that each time ``x`` is in, and how long it has gone
        on."""
        n = np.searchsorted(self.starts, just_after(x), side="right") - 1
        n = np.maximum(n, 0)
        return n, np.maximum(since_dates(x, self.starts[n]), 0.0)

    def _by(self, x) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """That phase, and the chances to work and to have failed by then in
        it."""
        n, y = self._in_phase(np.asarray(x, dtype=float))
        age = self.ages[n]
        return n, *from_age(self.life, age, age + np.minimum(y, self.interval))

    def cdf(self, x: np.ndarray) -> np.ndarray:
        """The chance that it has failed by ``x``."""
        n, _, fails = self._by(x)
        return self._before[n] + self.reach[n] * fails

    def sf(self, x: np.ndarray) -> np.ndarray:
        """The chance that it has not."""
        n, works, _ = self._by(x)
        return self.reach[n] * works

    def pdf(self, x: np.ndarray) -> np.ndarray:
        """The rate at which it comes to fail."""
        n, y = self._in_phase(np.asarray(x, dtype=float))
        out = np.zeros(len(n))
        for k in np.unique(n):
            on = (n == k) & (y < self.interval)
            age = self.ages[k]
            rate = density_from(self.life, age, age + y[on])
            out[on] = self.reach[k] * rate
        return out


class Replacing(NamedTuple):
    """How many of a unit's tasks are ones that replace it, as its events count
    all its tasks (``_point_availability.UnitEvents``): the ``first`` unit's,
    those of the units back from the first failure (``back``), and the
    ``others``, on the grid ``times``, before each point and how they bend
    between them, but for any up to ``since``, when the first can be; and their
    ``share`` of the tasks in the long run."""

    since: float
    first: Spans
    back: _on_schedule.Following
    times: np.ndarray
    others: np.ndarray
    bends: np.ndarray
    share: float

    def before(self, x: np.ndarray, rate: Optional[float]) -> np.ndarray:
        """Those expected before each ``x``, where the tasks come at ``rate``
        past the grid's end."""
        end = float(self.times[-1])
        begun = np.minimum(x, np.nextafter(end, np.inf))
        out = _read(self.times, self.others, self.bends, np.minimum(x, end))
        out[x <= self.since] = 0.0
        out += self.first.before(begun) + self.back.before(begun)
        return out + (rate or 0.0) * self.share * np.maximum(x - end, 0.0)


class Lattices(NamedTuple):
    """What becomes of a unit put in at 0 up to its first failure, as measures
    on a grid (see ``_point_availability._lattice``): when it fails
    (``fails``), its ``tasks`` and those that replace it (``replacing``); the
    failures of the phases that are followed by themselves (``now``); and the
    failures and the tasks of those after them (``late``, ``late_tasks``,
    ``late_replacing``), which start at the times ``begin``."""

    fails: np.ndarray
    tasks: np.ndarray
    replacing: np.ndarray
    now: np.ndarray
    late: np.ndarray
    late_tasks: np.ndarray
    late_replacing: np.ndarray
    begin: np.ndarray


class Served:
    """What the ``tasks`` that restore a unit of ``life`` only partly do to
    it, up to its first failure and its ``repair``, to ``end``: by the time
    since it is put in, and of the one put in at 0, once one that is live is
    in (``until_live``, if it may be dead on arrival).

    ``duration`` is how long each task takes: a survival function and
    quantiles, as a ``repair`` is (None: no time). ``step`` is the grid's.
    ``plan`` is what a grid leaves to be followed by itself: the tasks before
    the first failure, that failure and its repair, and the tasks until the
    next (see ``_point_availability._grid_curve``); but of the phases after
    the first ``_FOLLOWED``, or those few come to (``_FEW``), or that start at
    times so spread that the grid follows them (``_on_schedule.resolved``),
    the tasks before the first failure alone."""

    def __init__(
        self,
        life,
        tasks: Tasks,
        duration: Optional[Tuple[Callable, Any]],
        repair: Tuple[Callable, Any],
        until_live: Any,
        step: float,
        end: float,
    ):
        live, _ = dead_apart(life)
        self.life, self.tasks, self.duration = live, tasks, duration
        self.repair, self.step, self.end = repair, step, end
        self._known: Any = None
        # (Of its phases, those that can have begun by the end, or whose task
        # before them can.)
        least = 0.0 if duration is None else _lasting(*duration, end)[0]
        phases = int((end + least) / (tasks.interval + least) + 1e-9) + 1
        #: The chance that it comes to each of its phases, and to one more.
        self.reach = reached(live, tasks, phases)
        self.phases = len(self.reach) - 1
        self.ages = tasks.virtual_ages(np.arange(self.phases))
        #: Its tasks, and those of a unit put in at once.
        self.chain = self._chain(until_live)
        self.new = self.chain if until_live is None else self._chain(None)
        #: The first time that each phase can start.
        self.starts = np.array(
            [span.starts()[0] for span in self._begin(self.new, self.phases)]
        )
        followed = min(
            _on_schedule.resolved(self.new, step) + 2,
            int(np.sum(self.reach[:-1] > _FEW)),
            _FOLLOWED,
        )
        # (Those whose repairs outlast a phase go on on the grid.)
        self.split = _on_schedule.parted(*repair, tasks.interval, end)
        ages = self.ages[:followed]
        known = {age: self._phase(age) for age in set(ages)}
        self.own = [known[age] for age in ages]

    def _chain(self, until_live: Any) -> ChainDips:
        sf, splits = self.duration or (None, ())
        return ChainDips(
            self.tasks.interval,
            0.0,
            sf,
            splits,
            self.phases - 2,
            within=self.end,
            until_live=until_live,
            as_new=True,
            chances=self.reach[1:],
        )

    @staticmethod
    def _begin(chain: ChainDips, phases: int) -> list:
        """When each of so many phases starts of the unit whose tasks are
        ``chain``."""
        return [chain.put_in_after(n - 1) for n in range(phases)]

    def _phase(self, age: float) -> _on_schedule.Own:
        """What follows from a phase from the virtual ``age``, to its end."""
        life, due = self.life, min(self.tasks.interval, self.end)
        knots = np.asarray(point_knots(life), dtype=float) - age
        return _on_schedule.own(
            _cdf_from(life, age),
            knots[knots > 0.0],
            lambda y: density_from(life, age, age + y),
            due,
            self.split[0],
            self.step,
            self.end,
        )

    def _summed(self, chain: ChainDips, of: str) -> _on_schedule.Following:
        """What follows by each time from its phases that are followed by
        themselves: ``of`` each of them (see ``_on_schedule.Own``)."""
        starts = [
            _on_schedule.from_start(span, chance, getattr(own, of))
            for span, chance, own in zip(
                self._begin(chain, len(self.own)), self.reach, self.own
            )
        ]
        return _on_schedule.summed(starts, self.end)

    @cached_property
    def _exact(self) -> InPhases:
        """The time to its first failure, were its tasks the shortest that they
        can be."""
        return InPhases(
            self.life, self.tasks.interval, self.starts, self.ages, self.reach
        )

    @cached_property
    def splits(self) -> np.ndarray:
        """Where the time to its first failure may bend."""
        if self.new.fixed is not None:
            return self._exact.knots
        inside = self._failures.knots(0.0, self.end)
        return np.union1d(self._exact.knots, inside)

    @cached_property
    def _failures(self) -> _on_schedule.Following:
        return self._summed(self.new, "failed")

    @cached_property
    def _late(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Some times, the chance that one put in at 0 has failed by each in a
        phase not followed by itself, and the rate at which that rises."""
        size = int(np.rint(self.end / self.step)) + 1
        late = self.lattices(self.step, size).late
        t = self.step * np.arange(size)
        return t, _running(late), late / self.step

    def failed(self, x: np.ndarray) -> np.ndarray:
        """The chance that one has failed by ``x`` after it is put in."""
        x = np.asarray(x, dtype=float)
        if self.new.fixed is None:
            t, late, _ = self._late
            return self._failures.at(x) + np.interp(x, t, late)
        return self._exact.cdf(x)

    def failing(self, x: np.ndarray) -> np.ndarray:
        """The rate at which that rises."""
        x = np.asarray(x, dtype=float)
        if self.new.fixed is None:
            t, _, late = self._late
            return self._failures.rate(x) + np.interp(x, t, late)
        return self._exact.pdf(x)

    @cached_property
    def plan(self) -> tuple:
        """What is followed by itself, as ``_grid_curve`` takes it: ``chain``,
        how many of its maintenances, the ``OnSchedule``, and the repairs in
        two."""
        # One back from its first failure goes through the same phases again.
        begun, under_way = self._begun, []
        for (due, times, *rest), span in zip(begun, self._tasks_back):
            under_way.append((due, (*times, (span.ends, -1.0)), *rest))
        if self.duration is None:
            under_way = []
        counted = _on_schedule.Counted(
            _on_schedule.summed(begun, self.end),
            self._summed(self.chain, "failed"),
        )
        schedule = _on_schedule.OnSchedule(
            self._summed(self.chain, "repairing"),
            _on_schedule.summed(under_way, self.end),
            _on_schedule.Following([]),
            lambda within=None: counted,
            None,
            None,
            [],
        )
        return self.chain, self.chain.count, schedule, self.split

    @cached_property
    def _tasks_back(self) -> list:
        """The tasks of one put in at once that are followed by themselves."""
        count = min(len(self.own), self.phases - 1)
        return [self.new.maintained(n) for n in range(count)]

    @cached_property
    def _begun(self) -> list:
        """When each of those begins of the units back from the first failure
        (see ``_on_schedule.summed``)."""
        back = self._tabled(self._summed(self.chain, "back"))
        return [
            _on_schedule.from_start(span, span.chance, back)
            for span in self._tasks_back
        ]

    def replacing(self, lattice: np.ndarray) -> Replacing:
        """How many of its tasks replace it, ``lattice`` those of the other
        units on the grid."""
        every, others = self.tasks.every, _running(lattice)
        assert every is not None
        long_run = cycle(self.life, self.tasks)
        share = long_run.replaced / long_run.tasks if long_run.tasks else 0.0
        ours = range(every - 1, self.phases - 1, every)
        return Replacing(
            every * self.tasks.interval,
            Spans([self.chain.maintained(n) for n in ours]),
            _on_schedule.summed(self._begun[every - 1 :: every], self.end),
            self.step * np.arange(len(lattice)),
            others,
            _bends(others, lattice),
            share,
        )

    def _tabled(self, sums: _on_schedule.Following) -> _on_schedule.Tables:
        """``sums``, from 0 to the end, as one function."""
        knots = sums.knots(0.0, self.end)
        edges = _on_schedule.apart(np.append(0.0, knots), self.end)
        least = self.step / 1024.0
        size = float(sums.at(np.array([self.end]))[0])
        pieces = _on_schedule.sampled(sums.at, edges, least, size)
        return _on_schedule.Tables.of(pieces)

    def lattices(self, step: float, size: int) -> Lattices:
        """Its ``Lattices`` on a grid of so many points a ``step`` apart, kept
        for the last one asked for."""
        if self._known is None or self._known[0] != (step, size):
            self._known = (step, size), self._followed(step, size)
        return self._known[1]

    def _followed(self, step: float, size: int) -> Lattices:
        """Those: of each phase, its own and, an interval and a task later,
        the next one's."""
        interval, knots = self.tasks.interval, np.array(point_knots(self.life))
        t = step * np.arange(size)
        due = after = _short(_atom_lattice(1.0, interval, t))
        if self.duration is not None:
            sf, splits = self.duration
            took = _short(_lattice(*_cells(_ended(sf), t, splits)))
            after = _convolved(due, took, size)
        cells = min(int(interval / step) + 3, size)

        def phase(n: int) -> np.ndarray:
            """Its failures in its ``n``-th phase, from when that starts."""
            age = self.ages[n]
            cdf = _cdf_from(self.life, age)
            by = float(cdf(np.array([interval]))[0])
            splits = np.append(knots[knots > age] - age, interval)
            within = _points(step, cells, splits)
            own = _cells(_capped(cdf, interval, by), within, splits)
            return self.reach[n] * _lattice(*own)

        @cache
        def later(n: int) -> np.ndarray:
            """How much later than a phase the ``n``-th after it starts."""
            if n == 1:
                return after
            return _convolved(later(n // 2), later(n - n // 2), size)

        every, whole = self.tasks.every or np.inf, np.zeros(size)

        def phases(first: int, last: int) -> Tuple[np.ndarray, ...]:
            """The failures, the tasks and those that replace it of those from
            the ``first`` up to the ``last``, from when the ``first`` starts:
            of the first half of them and, later, of the rest."""
            if last - first == 1:
                task = self.reach[last] * due
                return (
                    phase(first),
                    task,
                    task[: len(task) * (last % every == 0)],
                )
            half = first + (last - first) // 2
            until = later(half - first)
            return tuple(
                _added(ours, _convolved(until, theirs, size))
                for ours, theirs in zip(
                    phases(first, half), phases(half, last)
                )
            )

        begun = int(np.sum(self.starts <= t[-1]))
        followed = min(len(self.own), begun)
        now = phases(0, followed)
        fails, tasks, replacing = whole, whole, whole
        if begun > followed:
            fails, tasks, replacing = (
                _added(whole, _convolved(later(followed), each, size))
                for each in phases(followed, begun)
            )
        later.cache_clear()  # (it refers to itself, and would live on)
        return Lattices(
            _added(fails, now[0]),
            _added(tasks, now[1]),
            _added(replacing, now[2]),
            _added(whole, now[0]),
            fails,
            tasks,
            replacing,
            self.starts[followed:begun],
        )


def to_first_failure(life, tasks: Tasks, takes: float) -> Tuple[Time, float]:
    """The time to the first failure of a unit of ``life``, each of its
    ``tasks`` (but the one that replaces it) taking a time of ``takes``; and
    when it is replaced if it has not failed by then (``inf`` for never)."""
    phases, replaced = tasks.every or _MOST_PHASES, np.inf
    if tasks.every is not None:
        replaced = tasks.every * tasks.interval + (tasks.every - 1) * takes
    reach = reached(life, tasks, phases)
    if tasks.every is None and len(reach) > phases and reach[-1] > _NONE:
        raise NotImplementedError(
            f"more than {phases} of its tasks may pass before it fails"
        )
    n = np.arange(len(reach) - 1)
    starts = n * (tasks.interval + takes)
    ages = tasks.virtual_ages(n)
    live, dead = dead_apart(life)
    lasts = InPhases(live, tasks.interval, starts, ages, reach)
    # (None that is not replaced comes to more phases than those.)
    last = starts[-1] + tasks.interval if tasks.every is None else np.inf
    return (
        Time(
            lambda x: dead + (1.0 - dead) * lasts.cdf(x),
            lasts.knots,
            lambda x: (1.0 - dead) * lasts.sf(x) * (np.asarray(x) < last),
        ),
        replaced,
    )


def _short(series: np.ndarray) -> np.ndarray:
    """``series`` without the zeros at its end."""
    return series[: int(np.max(np.flatnonzero(series), initial=0)) + 1]


def _added(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The sum of two series, the shorter ending in zeros."""
    out, other = (a.copy(), b) if len(a) >= len(b) else (b.copy(), a)
    out[: len(other)] += other
    return out


def _convolved(a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """The first ``size`` terms, at most, of the convolution of ``a`` and
    ``b``: as ``_Spectra.convolve``, by the FFT of the length they need."""
    if not (len(a) and len(b)):
        return np.zeros(0)
    most = min(len(a) + len(b) - 1, size)
    return _Spectra(max(len(a), len(b), most)).convolve(a, b, most)
