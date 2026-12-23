"""How many failures a unit serviced at given times has in each of a run of
windows from its state now, and in all of them: the chance of every number
(UC-106 of ``repyability/schedule/README.md``).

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

**A failure replaces the unit** (or puts it right as good as new): the
failures are ``_renewal_chain``'s chain with no planned renewals, its events
the cells of a grid cut at the services and at the windows' ends.

**A failure repaired in place** (``in_place``) leaves the unit as old as it
was. The services alone then say its age at any time, so its failures are a
Poisson process, and those in a window Poisson's, of mean the hazard the unit
runs through in it: exact. (Not under Kijima I: the age gained since the last
action counts from the last repair, whose time is not known.)
"""

from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Sequence, Tuple

import numpy as np

from repyability.maintenance._at_times import AtTimes
from repyability.maintenance._inspection_window import (
    _cuts,
    _edges,
    _Pass,
    _Solved,
    solved,
)
from repyability.maintenance._renewal_chain import Chain, counted_chain
from repyability.maintenance._window_cost import _TAIL, _Counted, windows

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


def _hazard(part) -> Callable[[np.ndarray], np.ndarray]:
    from repyability.rbd._point_availability import cumulative_hazard

    return lambda x: cumulative_hazard(part.reliability, x)


def _stretches(
    hazard: Callable,
    ages: Sequence[float],
    services: ServicesAt,
    edges: np.ndarray,
    new: bool = False,
) -> Iterator[Tuple[int, int, np.ndarray]]:
    """From one service to the next, ``(low, high, run)``: the hazard each
    unit has run through by each of the ``edges`` from the ``low``-th to the
    ``high``-th (the times of the ``services`` before the last are among
    them), serviced and never renewed. A row for each unit in at the start,
    ``ages`` old, then, with ``new``, one for each put in new at the middle
    of a cell so far (0 before it is)."""
    # Each unit's virtual age now, what the action before left it at, and
    # what it has run through.
    v, u = np.array(ages, float), np.zeros(len(ages))
    run = np.zeros(len(ages))
    low = 0
    at = np.searchsorted(edges, [t for t in services.times if t < edges[-1]])
    for high in [*at, edges.size - 1]:
        if high > low:
            stretch = edges[low : high + 1]
            aged = v[:, None] + (stretch - stretch[0])
            with np.errstate(invalid="ignore"):  # (inf - inf)
                gained = hazard(aged) - hazard(v)[:, None]
            # Past the end of its life, a unit fails at once.
            gained[np.isnan(gained)] = np.inf
            gained[:, 0] = 0.0
            each = run[:, None] + gained
            if new:
                # The stretch's own, from the middles of its cells on.
                middles = 0.5 * (stretch[:-1] + stretch[1:])
                since = np.maximum(stretch - middles[:, None], 0.0)
                aged = np.concatenate([aged, since])
                each = np.concatenate([each, hazard(since)])
                u = np.concatenate([u, np.zeros(high - low)])
            yield low, high, each
            v, run = aged[:, -1], each[:, -1]
        # (At the last edge, for nothing: no stretch is left.)
        v = u = services._leaves(v, u)
        low = high


def ran_through(part, age: float, services: ServicesAt, times) -> np.ndarray:
    """The hazard a unit ``age`` old at the start has run through by each of
    ``times``, serviced and never renewed: exact."""
    times = np.asarray(times, float)
    edges = np.unique(np.concatenate([[0.0], services.times, times.ravel()]))
    out = np.zeros(edges.size)
    for low, high, run in _stretches(_hazard(part), [age], services, edges):
        out[low : high + 1] = run[0]
    return out[np.searchsorted(edges, times)]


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
    for low, high, run in _stretches(hazard, ages, services, edges, new=True):
        # The chance each fails in each cell: that it has not by its start,
        # and that it does in it.
        with np.errstate(invalid="ignore"):  # (inf - inf)
            fails = np.exp(-run[:, :-1]) * -np.expm1(-np.diff(run, axis=1))
        fails[np.isinf(run[:, :-1])] = 0.0
        links[: run.shape[0], low:high] = fails
    return Chain(links[:starts], links[starts:], np.ones(cells, dtype=bool))


def _grid(
    services: ServicesAt, window: float, also=()
) -> Tuple[np.ndarray, np.ndarray]:
    """The window cut at the services (and at ``also``), and each piece's
    steps at the coarsest grid."""
    times = np.array([t for t in services.times if t < window])
    if times.size > MAX_SERVICES:
        raise NotImplementedError(
            f"{times.size} services in the window: at most {MAX_SERVICES} "
            "are worked out. Forecast a shorter window (an earlier end) or "
            "services less often (the task's every)."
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
        runs = [ran_through(part, age, services, edges) for age in ages]
        if not np.all(np.isfinite(runs)):
            raise ValueError(
                "The unit passes the end of its life in the window, and a "
                "repair in place leaves it there, to fail again at once, "
                "without end. Forecast a shorter window, or a unit its "
                "failures renew."
            )
        for i, j in windows(range(len(edges)), whole):
            yield [_poisson(run[j] - run[i]) for run in runs]
        return
    cuts, steps = _grid(services, float(edges[-1]), edges)
    hazard = _hazard(part)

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
        whole,
        f"{number} services and {edges.size - 1} windows",
    )


def expected_serviced(
    part, age: float, services: ServicesAt, window: float
) -> _Solved:
    """The unit's expected failures over ``window`` from ``age``, where a
    failure replaces it (as ``_inspection_window._inspected``, with nothing
    to find)."""
    cuts, steps = _grid(services, window)
    hazard, none = _hazard(part), np.zeros(len(services.times))

    def solve(steps: np.ndarray) -> _Pass:
        edges = _edges(cuts, steps)
        each = _chain(hazard, [age], services, edges).expected[0]
        return _Pass(edges, np.append(0.0, np.cumsum(each)), none)

    def work(steps: np.ndarray) -> float:
        return float(steps.sum()) ** 2

    return solved(solve, steps, window, work)


def simulated_serviced(
    part,
    plan,
    edges: np.ndarray,
    tally: Callable,
    mc_samples: int,
    cu: float,
    rng,
) -> np.ndarray:
    """``_window_cost._simulate``'s failures, of a serviced unit: each fails
    where the hazard it has run through since the last failure reaches an
    exponential draw, whatever the services leave its age at."""
    from repyability.rbd._campaign_runs import _age_at

    services, hazard = plan.at, _hazard(part)
    failures = np.zeros((len(edges) - 1, mc_samples), dtype=int)
    horizon = float(edges[-1])
    now, left = np.zeros(mc_samples), rng.exponential(size=mc_samples)
    v, u = np.full(mc_samples, plan.age), np.zeros(mc_samples)
    for end in [*(t for t in services.times if t < horizon), horizon]:
        active = np.arange(mc_samples)
        while active.size:
            level = hazard(v[active]) + left[active]
            fails_at = _age_at(part.reliability, np.exp(-level))
            when = now[active] + np.maximum(fails_at - v[active], 0.0)
            fails = when < end
            on = active[~fails]
            aged = v[on] + (end - now[on])
            left[on] -= hazard(aged) - hazard(v[on])
            v[on], now[on] = aged, end
            active, when = active[fails], when[fails]
            tally(failures, active, when, cu)
            if services.in_place:
                v[active] += when - now[active]
            else:
                v[active] = u[active] = 0.0
            now[active] = when
            left[active] = rng.exponential(size=active.size)
        v = services._leaves(v, u)
        u = v.copy()
    return failures
