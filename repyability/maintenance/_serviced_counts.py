"""How many failures a unit serviced at given times has in each of a run of
windows from its state now, and in all of them: the chance of every number
(UC-106 and UC-111 of ``repyability/schedule/README.md``).

**The model.** A service neither replaces the unit nor finds anything: it
leaves it at a virtual age, by the simulation's rule (``_ImperfectComponent.
maintained``). From ``v`` before it, and ``u`` after the action before (0
for a unit put in new; the one in at the start has had none since new),
Kijima II's factor ``q`` leaves ``q v``, Kijima I's ``u + q (v - u)``, and a
virtual age to restore to is that age, whatever ``v`` was. Between the
services the unit ages as it runs. So the hazard that a unit put in at any
time has run through by any later one, ``H(v + x) - H(v)`` summed over the
stretches of ``x`` from one service to the next, is known, and it has not
failed by then with chance ``exp`` of minus it (``_stretches``).

**A service can keep the unit on its life instead** (``ratio``): once it has
run ``overdue_after`` since its last service, or since it was put in new, a
unit is overdue, its hazard ``ratio`` times that of its age, until the next
service. From one service to the next that is from a known age on
(``late``), so the hazard it has run through is known as before
(``_level``). A repair in place is no service: it leaves the unit as overdue
as it was.

**A failure replaces the unit** (or puts it right as good as new): the
failures are ``_renewal_chain``'s chain with no planned renewals, its events
the cells of a grid cut at the services and at the windows' ends.

**A failure repaired in place** (``in_place``) leaves the unit as old as it
was. The services alone then say its age at any time, so its failures are a
Poisson process, and those in a window Poisson's, of mean the hazard the unit
runs through in it: exact. (Not under Kijima I: the age gained since the last
action counts from the last repair, whose time is not known.)
"""

import math
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Iterator, List, Sequence, Tuple, Union

import numpy as np

from repyability.maintenance._at_times import AtTimes, Expected
from repyability.maintenance._dead_on_arrival import (
    dead_share,
    hazard_in,
    working,
)
from repyability.maintenance._inspection_window import (
    _BLOCK,
    _cuts,
    _edges,
    _Pass,
    _Solved,
    _soon,
    solved,
)
from repyability.maintenance._renewal_chain import Chain, counted_chain
from repyability.maintenance._window_cost import _TAIL, _Counted, windows
from repyability.rbd._sampling import age_spent

#: The most services in a window.
MAX_SERVICES = 2000


@dataclass(frozen=True)
class ServicesAt(AtTimes):
    """Services of a unit at given times: what each does to its virtual age,
    and whether its failures are repaired in place."""

    #: ``"kijima1"`` or ``"kijima2"`` and its factor, or ``"to_age"`` and
    #: the virtual age.
    rule: str = field(default="kijima2", kw_only=True)
    q: float = field(default=1.0, kw_only=True)
    in_place: bool = field(default=False, kw_only=True)
    #: The hazard's multiple while a unit is overdue, having run
    #: ``overdue_after`` since its last service or since it was new; and
    #: what the one in at the start had run since.
    ratio: float = field(default=1.0, kw_only=True)
    overdue_after: float = field(default=np.inf, kw_only=True)
    since: float = field(default=0.0, kw_only=True)

    _POLICY = "serviced"
    _TIMES = (
        "times must be the services' times from now, in order, each at least 0"
    )
    _ALONE = (
        "A serviced unit has no planned replacements: give no every, "
        "resets, since_renewal or calendar with its service."
    )

    def _price(self, part) -> None:
        return None  # it has no planned replacements

    def _leaves(self, v: np.ndarray, u: np.ndarray) -> np.ndarray:
        """The virtual ages a service leaves units at that are at ``v`` and
        were at ``u`` after the action before."""
        if self.rule == "to_age":
            return np.full(v.shape, self.q)
        return self.q * v if self.rule == "kijima2" else u + self.q * (v - u)

    def _late(self, ages: np.ndarray) -> np.ndarray:
        """The virtual ages at which the units in at the start, ``ages``
        old, are overdue."""
        return ages + max(self.overdue_after - self.since, 0.0)

    def _bends(self) -> np.ndarray:
        return np.append(self.times, self._overdue())

    def _overdue(self) -> np.ndarray:
        """When a unit in since the last service, or since the start, is
        overdue, where the next service is later."""
        late = np.append(-self.since, self.times) + self.overdue_after
        return late[late < np.append(self.times, np.inf)]

    def _level(self, hazard: Callable, aged, late) -> np.ndarray:
        """The cumulative hazard units run through by the virtual ages
        ``aged``, overdue from the ages ``late`` on."""
        level = hazard(np.minimum(aged, late))
        over = aged > late
        if np.any(over):
            with np.errstate(invalid="ignore"):  # (inf - inf)
                past = level + self.ratio * (hazard(aged) - level)
            # Past the end of its life.
            past[np.isnan(past)] = np.inf
            level = np.where(over, past, level)
        return level

    def _own(self, hazard: Callable, level: np.ndarray, late) -> np.ndarray:
        """``_level`` undone: the cumulative hazard, the life's own, at the
        ages by which units overdue from ``late`` have run through
        ``level``."""
        before = hazard(late)
        with np.errstate(invalid="ignore"):  # (inf - inf)
            past = before + (level - before) / self.ratio
        return np.where(level > before, past, level)


def _stretches(
    hazard: Callable,
    ages: Sequence[float],
    services: ServicesAt,
    edges: np.ndarray,
    new: np.ndarray = np.array([]),
) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
    """From one service to the next, ``(low, high, run, gained)``: the
    hazard each unit has run through by each of the ``edges`` from the
    ``low``-th to the ``high``-th (the times of the ``services`` before the
    last are among them), serviced and never renewed; and that since the
    ``low``-th alone, of the units in at the start. ``run`` has a row for
    each of those, ``ages`` old, then one for each put in new at one of the
    times ``new`` (in order, none a service's) so far (0 before it is)."""
    # Each unit's virtual age now, what the action before left it at, the
    # age at which it is overdue, and what it has run through.
    v, u = np.array(ages, float), np.zeros(len(ages))
    late = services._late(v)
    run = np.zeros(len(ages))
    low = 0
    at = np.searchsorted(edges, [t for t in services.times if t < edges[-1]])
    for high in [*at, edges.size - 1]:
        if high > low:
            stretch = edges[low : high + 1]
            aged = v[:, None] + (stretch - stretch[0])
            with np.errstate(invalid="ignore"):  # (inf - inf)
                level = services._level(hazard, aged, late[:, None])
                gained = level - hazard(v)[:, None]
            # Past the end of its life, a unit fails at once.
            gained[np.isnan(gained)] = np.inf
            gained[:, 0] = 0.0
            each = run[:, None] + gained
            own = new[(new > stretch[0]) & (new < stretch[-1])]
            if own.size:
                since = np.maximum(stretch - own[:, None], 0.0)
                aged = np.concatenate([aged, since])
                level = services._level(hazard, since, services.overdue_after)
                each = np.concatenate([each, level])
                u = np.concatenate([u, np.zeros(own.size)])
            yield low, high, each, gained[: len(ages)]
            v, run = aged[:, -1], each[:, -1]
        # (At the last edge, for nothing: no stretch is left.)
        v = u = services._leaves(v, u)
        late = v + services.overdue_after
        low = high


def ran_through(part, age: float, services: ServicesAt, times) -> np.ndarray:
    """The hazard a unit ``age`` old at the start runs through in each
    stretch, from there, that ends at one of ``times`` (in order), serviced
    and never renewed: exact, and each to its own digits."""
    times = np.asarray(times, float)
    edges = np.unique(np.concatenate([[0.0], services.times, times]))
    hazard, cells = hazard_in(part.reliability), np.zeros(edges.size - 1)
    for low, high, _, gained in _stretches(hazard, [age], services, edges):
        with np.errstate(invalid="ignore"):  # (inf - inf: it had failed)
            cells[low:high] = np.nan_to_num(np.diff(gained[0]), posinf=np.inf)
    last = np.searchsorted(edges, times)
    starts = np.append(0, last[:-1])
    return np.array([np.sum(cells[i:j]) for i, j in zip(starts, last)])


def _in_place(
    part, ages: Sequence[float], services: ServicesAt, times
) -> List[np.ndarray]:
    """``ran_through`` for units of each of ``ages`` whose failures are
    repaired in place: how many each is expected to have in each stretch
    that ends at one of ``times``."""
    runs = [ran_through(part, age, services, times) for age in ages]
    if not np.all(np.isfinite(runs)):
        raise ValueError(
            "The unit passes the end of its life in the window, and a "
            "repair in place leaves it there, to fail again at once, "
            "without end. Forecast a shorter window, or a unit its "
            "failures renew."
        )
    return runs


def _middles(edges: np.ndarray) -> np.ndarray:
    """Where a cell's new units are taken to be put in."""
    return 0.5 * (edges[:-1] + edges[1:])


def _fails(before: np.ndarray, by: np.ndarray) -> np.ndarray:
    """The chance that a unit has not failed ``before``, given by the hazard
    it has run through, and has ``by`` a later time."""
    with np.errstate(invalid="ignore"):  # (inf - inf)
        fails = np.exp(-before) * -np.expm1(before - by)
    fails[np.isinf(before)] = 0.0
    return fails


def _chain(
    hazard: Callable,
    ages: Sequence[float],
    services: ServicesAt,
    edges: np.ndarray,
) -> Chain:
    """The renewals of a unit from ``ages`` old at the start (one of them or
    another: each its own unit), on the cells between ``edges``."""
    starts, cells = len(ages), edges.size - 1
    links = np.zeros((starts + cells, cells))
    runs = _stretches(hazard, ages, services, edges, _middles(edges))
    for low, high, run, _ in runs:
        links[: run.shape[0], low:high] = _fails(run[:, :-1], run[:, 1:])
    return Chain(links[:starts], links[starts:], np.ones(cells, dtype=bool))


def _within(
    hazard: Callable,
    age: float,
    services: ServicesAt,
    edges: np.ndarray,
    each: np.ndarray,
    cells: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """The expected failures from the start of each of ``cells`` (those
    between ``edges``) to each of ``times`` in it, of a unit ``age`` old at
    the start that is expected to fail ``each`` times in each cell: as
    ``_chain`` has a whole cell's."""
    served = [t for t in services.times if t < edges[-1]]
    failed, weight = np.empty(times.size), np.append(1.0, each)
    room = max(1, _BLOCK // weight.size)
    for some in range(0, times.size, room):
        block = slice(some, some + room)
        starts, ends, cell = edges[cells[block]], times[block], cells[block]
        at = np.unique(np.concatenate([[0.0], served, starts, ends]))
        a, x = np.searchsorted(at, starts), np.searchsorted(at, ends)
        by = np.empty(ends.size)
        runs = _stretches(hazard, [age], services, at, _middles(edges))
        for low, high, run, _ in runs:
            here = np.flatnonzero((low < x) & (x <= high))
            fails = _fails(run[:, a[here] - low], run[:, x[here] - low])
            # Those of the units put in before the cell.
            fails[np.arange(run.shape[0])[:, None] > cell[here]] = 0.0
            by[here] = np.einsum("i,ij->j", weight[: run.shape[0]], fails)
        # And of its own, put in at the middle of what has passed of it.
        own = 0.5 * (ends - starts)
        own = services._level(hazard, own, services.overdue_after)
        failed[block] = by / np.exp(-own)
    return failed


def _grid(
    part, ages: Sequence[float], services: ServicesAt, window: float, also=()
) -> Tuple[np.ndarray, np.ndarray]:
    """The window cut at the services, where the unit is overdue, soon after
    it is known to be new (and at ``also``), and each piece's steps at the
    coarsest grid."""
    times = np.array([t for t in services.times if t < window])
    if times.size > MAX_SERVICES:
        raise NotImplementedError(
            f"{times.size} services in the window: at most {MAX_SERVICES} "
            "are worked out. Forecast a shorter window (an earlier end) or "
            "services less often (the task's every)."
        )
    # The unit in at the start was new its age ago, and one is after a
    # service that leaves it none.
    new = -np.unique(ages)[::-1]
    if services.q == 0.0:
        new = np.unique(np.append(new, times))
    also = np.concatenate(
        [
            services._overdue(),
            _soon(working(part.reliability), new, window),
            also,
        ]
    )
    return _cuts(times, window, 0.0, also)


def _poisson(mean: float) -> _Counted:
    """The chance of each number of failures that come at random, ``mean``
    of them expected."""
    from scipy.stats import poisson

    chances = poisson.pmf(np.arange(poisson.isf(_TAIL, mean) + 2), mean)
    return _Counted(chances[:, None], chances[:, None])


def counted_serviced(
    part, plans, edges: np.ndarray, whole: bool
) -> Iterator[List[_Counted]]:
    """The counts in each window between ``edges`` (and, with ``whole``, in
    all of them, last) of a unit serviced as ``plans`` have it, from each
    plan's age: as ``_window_cost.counted``."""
    services, ages = plans[0].at, [plan.age for plan in plans]
    if services.in_place:
        runs = _in_place(part, ages, services, edges)
        for i, j in windows(range(len(edges)), whole):
            yield [_poisson(np.sum(run[i + 1 : j + 1])) for run in runs]
        return
    cuts, steps = _grid(part, ages, services, float(edges[-1]), edges)
    hazard = hazard_in(part.reliability)

    def chain(steps: np.ndarray) -> Tuple[Chain, np.ndarray]:
        cells = _edges(cuts, steps)
        found = _chain(hazard, ages, services, cells)
        return found, np.searchsorted(cells, edges)

    renewals = float(chain(steps)[0].expected.sum(axis=1).max())
    number = sum(t < edges[-1] for t in services.times)
    yield from counted_chain(
        chain,
        steps,
        0,
        renewals,
        windows(range(edges.size), whole),
        part.reliability,
        f"{number} services and {edges.size - 1} windows",
    )


def expected_serviced(
    part, age: float, services: ServicesAt, window: float
) -> Union[_Solved, Expected]:
    """The unit's expected failures over ``window`` from ``age``: exact where
    they are repaired in place, and where one replaces it as
    ``_inspection_window._inspected``, with nothing to find. (Those of a new
    unit dead on arrival at the start are apart.)"""
    if services.in_place:
        _in_place(part, [age], services, [window])
        in_each = partial(ran_through, part, age, services)
        return Expected(
            lambda ends: np.cumsum(in_each(ends)),
            np.zeros(len(services.times)),
            0.0,
            in_each,
        )
    cuts, steps = _grid(part, [age], services, window)
    hazard, none = hazard_in(part.reliability), np.zeros(len(services.times))
    # Each that fails is followed by those put in dead before one that works.
    dead = dead_share(part.reliability)

    def solve(steps: np.ndarray) -> _Pass:
        edges = _edges(cuts, steps)
        each = _chain(hazard, [age], services, edges).expected[0]
        within = partial(_within, hazard, age, services, edges, each)
        run = _Pass(edges, np.append(0.0, np.cumsum(each)), none, within)
        return run.with_dead(dead)

    def work(steps: np.ndarray) -> float:
        return float(steps.sum()) ** 2

    return solved(solve, steps, window, work)


def simulated_serviced(
    part,
    plan,
    edges: np.ndarray,
    tally: Callable,
    put_in: Callable,
    mc_samples: int,
    cu: float,
    rng,
) -> np.ndarray:
    """``_window_cost._simulate``'s failures, of a serviced unit: each fails
    where the hazard it has run through since the last failure reaches an
    exponential draw, whatever the services leave its age at."""
    services, hazard = plan.at, hazard_in(part.reliability)
    if services.in_place:  # refuses one that would fail without end
        _in_place(part, [plan.age], services, edges)
    dead = dead_share(part.reliability)
    failures = np.zeros((len(edges) - 1, mc_samples), dtype=int)
    horizon = float(edges[-1])
    now, left = np.zeros(mc_samples), rng.exponential(size=mc_samples)
    v, u = np.full(mc_samples, plan.age), np.zeros(mc_samples)
    late = services._late(v)
    if plan.age == 0.0 and services.in_place:
        once = np.arange(0)
        if dead:
            once = np.flatnonzero(rng.random(mc_samples) < dead)
        first = np.zeros(len(once), dtype=int)
        tally(failures, once, np.zeros(len(once)), cu, first)
    elif plan.age == 0.0:
        first = np.zeros(mc_samples, dtype=int)
        put_in(failures, np.arange(mc_samples), now, first)
    for end in [*(t for t in services.times if t < horizon), horizon]:
        active = np.arange(mc_samples)
        while active.size:
            level = services._level(hazard, v[active], late[active])
            own = services._own(hazard, level + left[active], late[active])
            if dead:  # those dead on arrival have failed before them
                own = own - math.log1p(-dead)
            fails_at = age_spent(part.reliability, own)
            when = now[active] + np.maximum(fails_at - v[active], 0.0)
            fails = when < end
            on = active[~fails]
            aged = v[on] + (end - now[on])
            left[on] -= services._level(hazard, aged, late[on]) - level[~fails]
            v[on], now[on] = aged, end
            active, when = active[fails], when[fails]
            tally(failures, active, when, cu)
            if services.in_place:
                v[active] += when - now[active]
            else:
                put_in(failures, active, when)
                v[active] = u[active] = 0.0
                late[active] = services.overdue_after
            now[active] = when
            left[active] = rng.exponential(size=active.size)
        v = services._leaves(v, u)
        u, late = v.copy(), v + services.overdue_after
    return failures
