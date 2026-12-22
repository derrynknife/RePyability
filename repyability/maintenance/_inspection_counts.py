"""How many failures, and how many changes on a warning, a part inspected
at given times has in each of a run of windows from its state now, and in
all of them: the chance of every pair of numbers (UC-104 of
``repyability/schedule/README.md``).

The model and its grid are ``_inspection_window``'s (UC-90), which gives
the expected numbers: a part shows a warning ``X`` (the P-F interval)
before it fails, an inspection while it shows finds it with chance ``p``
and the part is changed for a new one then, and a part whose warning none
finds fails and is replaced then.

**The chain.** So a part is renewed at an inspection or by a failure (in a
cell of the grid), and the part put in there is next renewed at a later
one, or by a failure later in the same cell, with the chances
``_Chances`` gives. The renewals are a chain that only goes forward:
``links[d, e]`` is the chance that a part put in at event ``d`` is next
renewed at event ``e``, the inspections and the cells being the events in
the order they come, and ``first[e]`` the chance that the part in at the
start is first renewed at ``e``. The expected number of renewals at each
event is ``w = first + w links``, which is UC-90's.

**A window's counts.** A window is a run of events: its cells, and the
inspections in it. Its first renewal is at ``e`` with chance ``first[e] +
sum of w[d] links[d, e]`` over the events ``d`` before the window: one
change if ``e`` is an inspection, one failure if it is a cell. From there
the chain is followed inside the window with both numbers kept. With
``v_j[e]`` the chance that its ``n``-th renewal is at ``e`` with ``j`` of
the ``n`` changes, the window ends there, with ``n - j`` failures and ``j``
changes, with chance ``sum of v_j[e] (1 - sum of links[e, e'])``, ``e'``
the events of the window; and the rest, ``v_j links``, is the ``(n +
1)``-th renewal. It stops when the chance of more is below ``_TAIL``. The
whole span is a window of every event. A window's own first renewal
carries all that came before it, so its counts are worked out through
every earlier window, not from a part started afresh.

**Numerically.** The cells are cut at the inspections, at each plus ``X``
and at the windows' ends, so that every link is exact but for where in a
cell its new parts are taken (the middle): right to the square of the
step. All the windows are worked out on one grid and on one twice as fine,
every chance taken from the two by Richardson's step, the grid halved
until no chance differs between the two by more than ``TOLERANCE``
(``_two_grids``), or until the next would take too much work: the links
are a number for each pair of events (at most ``WORK`` of ``_two_grids``,
some 6,300 events), and the counts take a multiplication a pair for each
number of renewals and each way to split it (at most ``MOST_WORK``). The
precision given says how close the last grid is; where the first two would
pass either, the windows are refused.

**An inspection at a window's edge** is in the window that starts there,
as every event is. On dates that is not enough: one on the last day of a
month the part does not run that day is at the time on its clock at which
the next month starts, and it is the month's that its date is in. So
``InspectionRounds`` says how many inspections come before each edge
(``_before``), and the calendar's says it by date.

**A fleet's parts** of other ages differ in ``first`` alone: they share the
links.
"""

from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

from repyability.maintenance._decisions import _number, _survival_at
from repyability.maintenance._inspection_window import (
    _Chances,
    _edges,
    _grid,
    _in_order,
    _solve,
)
from repyability.maintenance._two_grids import (
    TOLERANCE,
    WORK,
    extrapolated,
    refined,
)
from repyability.maintenance._window_cost import _TAIL, _Counted

#: The most multiplications the counts may take on the last grid, some
#: half a minute's.
MOST_WORK = 1.0e11


def check_inspection(pf_interval, detection_probability, found_cost) -> None:
    """What an inspection for a warning is given by: its P-F interval, its
    chance of finding the warning and what a change on one costs."""
    _number(pf_interval, "pf_interval", strict=True)
    p = _number(detection_probability, "detection_probability")
    if not 0.0 < p <= 1.0:
        raise ValueError(
            "detection_probability is a probability, more than 0 and "
            f"at most 1; got {detection_probability!r}."
        )
    if found_cost is not None:
        _number(found_cost, "found_cost")


@dataclass(frozen=True)
class InspectionRounds:
    """Inspections of a part for a warning, at given times: each finds a
    warning that shows with the same chance, and the part is then changed
    for a new one, before it fails (on condition).

    Plain data for the ``rounds=`` of
    [`NonRepairable.cost_distribution`][repyability.NonRepairable.cost_distribution],
    [`cost_by_window`][repyability.NonRepairable.cost_by_window] and
    [`counts_by_window`][repyability.NonRepairable.counts_by_window]. The
    warning comes ``pf_interval`` before the failure (the P-F interval), or
    when the part is put in if its life is shorter; one no inspection finds
    ends in a failure, and the part is replaced then. A new part meets the
    inspections after it is put in. On dates, a task's inspections are
    [`failures_by_period`][repyability.schedule.failures_by_period]'s.

    Parameters
    ----------
    times : array_like
        When the part is inspected, from now, increasing; one at 0 (now)
        can find the warning of the part in. Those at or past the last
        window's end are not reached.
    pf_interval : float
        The time from the warning to the failure, more than 0, in the
        part's unit, on its clock.
    detection_probability : float, optional
        The chance an inspection finds a warning that is there, more than
        0 and at most 1; by default 1.
    found_cost : float, optional
        What a change on a warning costs, at least 0; by default the
        part's ``planned_cost``. An inspection's own cost is not in the
        part's costs: it is certain, and yours to add.

    Examples
    --------
    A bearing that fails at random, 1 in 10,000 hours, inspected every 500
    hours for a warning that comes 240 hours before it fails, seen 8 times
    in 10; over a year of 4,000 hours, the chance of no failure and of no
    change on a warning:

    >>> import surpyval as surv
    >>> from repyability import InspectionRounds, NonRepairable
    >>> bearing = NonRepairable(surv.Exponential.from_params([1e-4]))
    >>> rounds = InspectionRounds(
    ...     [500.0 * k for k in range(1, 8)],
    ...     pf_interval=240.0, detection_probability=0.8,
    ... )
    >>> year = bearing.counts_by_window([4000.0], rounds=rounds).total
    >>> round(float(year.failure_probabilities[0]), 4)
    0.7646
    >>> round(float(year.planned_probabilities[0]), 4)
    0.8745
    """

    times: Tuple[float, ...]
    pf_interval: float = field(kw_only=True)
    detection_probability: float = field(default=1.0, kw_only=True)
    found_cost: Optional[float] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        try:
            times = np.atleast_1d(np.asarray(self.times, dtype=float))
        except (TypeError, ValueError):
            times = np.array([np.nan])
        if not (
            times.ndim == 1
            and np.all(np.isfinite(times))
            and np.all(times >= 0.0)
            and np.all(np.diff(times) > 0.0)
        ):
            raise ValueError(
                "times must be the inspections' times from now, "
                f"increasing, each at least 0; got {self.times!r}."
            )
        object.__setattr__(self, "times", tuple(times.tolist()))
        check_inspection(
            self.pf_interval, self.detection_probability, self.found_cost
        )

    def _before(self, edges: np.ndarray) -> np.ndarray:
        """How many of the inspections come before each of the windows'
        ``edges``: one at an edge is in the window that starts there."""
        return np.searchsorted(self.times, edges, side="left")

    def _factors(self, factor: Callable) -> np.ndarray:
        """The discount factor at each inspection, ``factor`` giving a
        time's."""
        return factor(np.array(self.times))


class _Chain:
    """The renewals of a part from ``ages`` old at the start (one of them
    or another: each its own part), on the cells between ``edges``."""

    def __init__(
        self,
        survival: Callable,
        ages: List[float],
        rounds: np.ndarray,
        pf: float,
        p: float,
        edges: np.ndarray,
    ):
        from scipy.linalg import solve_triangular

        chances = _Chances(survival, rounds, pf, p)
        starts, size = len(ages), rounds.size + edges.size - 1
        links = np.zeros((starts + size, size))
        # Each part's start (put in ``age`` before it), then each event:
        # when a part put in there is, the first inspection it meets, and
        # its life's conditioning.
        s = np.concatenate([-np.asarray(ages, float), np.empty(size)])
        after = np.zeros(starts + size, dtype=int)
        scale = np.ones(starts + size)
        scale[:starts] = 1.0 / survival(np.asarray(ages, float))
        self.failed = np.zeros(size, dtype=bool)
        for e, (met, j) in enumerate(_in_order(rounds, edges)):
            n = starts + e
            if j is None:
                links[:n, e] = p * chances.shows(met, s[:n], after[:n])
                s[n], after[n] = rounds[met], met + 1
            else:
                a, b = edges[j], edges[j + 1]
                links[:n, e] = chances.fails(met, a, b, s[:n], after[:n])
                # The cell's own new parts, from its middle on.
                s[n], after[n] = 0.5 * (a + b), met
                links[n, e] = chances.fails_at_once(b - s[n])
                self.failed[e] = True
        links *= scale[:, None]
        self.first, self.links = links[:starts], links[starts:]
        # The expected renewals at each event: w = first + w links.
        rest = -self.links
        rest[np.diag_indices(size)] += 1.0
        self.expected = solve_triangular(rest, self.first.T, trans="T").T
        self.edges = edges

    def position(self, times: np.ndarray, before: np.ndarray) -> np.ndarray:
        """How many events come before each of the windows' edges, at
        ``times`` with so many inspections ``before`` them."""
        return np.searchsorted(self.edges[1:], times, side="right") + before

    def counts(self, start: int, low: int, high: int) -> np.ndarray:
        """``P[i, j]``: the chance of ``i`` failures and ``j`` changes on a
        warning at the events from ``low`` to ``high``, for the part in at
        the ``start``-th age."""
        before = self.expected[start, :low] @ self.links[:low, low:high]
        at = self.first[start, low:high] + before
        links = self.links[low:high, low:high]
        ends = 1.0 - links.sum(axis=1)
        failed = self.failed[low:high]
        # (n, the least j, the chance of each j from it): n renewals.
        rows = [(0, 0, np.array([1.0 - at.sum()]))]
        n, first, v = 1, 0, np.stack([at * failed, at * ~failed])
        while True:
            likely = np.flatnonzero(v.sum(axis=1) >= _TAIL)
            if likely.size == 0:
                break
            v = v[likely[0] : likely[-1] + 1]
            first += int(likely[0])
            rows.append((n, first, v @ ends))
            on = v @ links
            v = np.zeros((on.shape[0] + 1, high - low))
            v[:-1] = on * failed
            v[1:] += on * ~failed
            n += 1
        P = np.zeros(
            (
                1 + max(n - j for n, j, _ in rows),
                max(j + chance.size for _, j, chance in rows),
            )
        )
        for n, j, chance in rows:
            P[
                n - np.arange(j, j + chance.size), j + np.arange(chance.size)
            ] = chance
        return P


def counted_inspected(
    part, plans, edges: np.ndarray, whole: bool
) -> Iterator[List[_Counted]]:
    """The counts in each window between ``edges`` (and, with ``whole``, in
    all of them, last) of a part inspected as ``plans`` have it, from each
    plan's age: as ``_window_cost.counted``."""
    rounds = plans[0].rounds
    pf, p = float(rounds.pf_interval), float(rounds.detection_probability)
    ages = [plan.age for plan in plans]
    before = rounds._before(edges)
    times = np.array(rounds.times[: before[-1]], float)
    span = float(edges[-1])

    def survival(x) -> np.ndarray:
        return _survival_at(part.reliability, x)

    cuts, steps = _grid(survival, ages, times, span, pf, edges)
    renewals = 0.0
    for age in ages:
        once = _solve(survival, age, times, span, pf, p, _edges(cuts, steps))
        renewals = max(renewals, once.failed[-1] + once.found.sum())
    # The links are a number for each pair of events; the counts take every
    # number of renewals there can be, and the ways to split it there can
    # be, a multiplication a pair for each.
    each = (renewals + 8.0 * renewals**0.5 + 8.0) ** 1.5

    def work(steps: np.ndarray) -> float:
        pairs = (float(steps.sum()) + times.size) ** 2
        return pairs * max(1.0, each * WORK / MOST_WORK)

    if work(2 * steps) > WORK:
        raise NotImplementedError(
            "The chance of each number of failures and changes takes too "
            f"much work: {times.size} inspections and {edges.size - 1} "
            f"windows, over which the part is renewed some {renewals:,.3g} "
            "times. Give fewer or shorter windows, a shorter span, or "
            "inspections less often; or, in model time, method='simulate'."
        )

    def solve(steps: np.ndarray) -> List[List[np.ndarray]]:
        chain = _Chain(survival, ages, times, pf, p, _edges(cuts, steps))
        ends = chain.position(edges, before)
        windows = list(zip(ends[:-1], ends[1:]))
        if whole:
            windows.append((0, ends[-1]))
        return [
            [chain.counts(k, low, high) for k in range(len(ages))]
            for low, high in windows
        ]

    def close(fine, coarse) -> bool:
        return all(
            _Counted(f, c).precision <= TOLERANCE
            for one, other in zip(fine, coarse)
            for f, c in zip(one, other)
        )

    fine, coarse = refined(solve, steps, close, work)
    for one, other in zip(fine, coarse):
        yield [_richardson(f, c) for f, c in zip(one, other)]


def _richardson(fine: np.ndarray, coarse: np.ndarray) -> _Counted:
    """Each chance by Richardson's step from the two grids. It can go below
    0, by no more than the grids are apart, where a chance is next to none:
    a chance lies in [0, 1], and 0 is then nearer it."""
    fine, coarse = _Counted(fine, coarse).on_both_grids()
    return _Counted(np.maximum(extrapolated(fine, coarse), 0.0), coarse)


def simulated_inspected(
    plan,
    edges: np.ndarray,
    draw: Callable,
    tally: Callable,
    mc_samples: int,
    cu: float,
    cp: float,
    rng,
) -> Tuple[np.ndarray, np.ndarray]:
    """``_window_cost._simulate`` of an inspected part: each cycle ends at
    the first inspection that finds its warning, or in a failure."""
    rounds = plan.rounds
    before = rounds._before(edges)
    times = np.array(rounds.times[: before[-1]], float)
    # Each inspection plus the P-F interval, as the numerical route has it.
    ends_of = times + float(rounds.pf_interval)
    window = np.searchsorted(before, np.arange(times.size), side="right") - 1
    horizon = float(edges[-1])
    failures = np.zeros((len(edges) - 1, mc_samples), dtype=int)
    changes = np.zeros((len(edges) - 1, mc_samples), dtype=int)
    fails = draw(mc_samples, True)
    meets = np.zeros(mc_samples, dtype=int)
    active = np.arange(mc_samples)
    while len(active):
        f = fails[active]
        # The first inspection its warning shows at that it meets, those
        # that miss it, and whether one finds it before it fails.
        k = np.maximum(np.searchsorted(ends_of, f, "left"), meets[active])
        k += rng.geometric(rounds.detection_probability, len(active)) - 1
        found = k < np.searchsorted(times, f, "left")
        failed = ~found & (f < horizon)
        tally(failures, active[failed], f[failed], cu)
        at = k[found]
        tally(changes, active[found], times[at], cp, window[at], at)
        when = f.copy()
        when[found] = times[at]
        meets[active] = np.searchsorted(times, when, "right")
        on = found | failed
        active, when = active[on], when[on]
        fails[active] = when + draw(len(active), False)
    return failures, changes
