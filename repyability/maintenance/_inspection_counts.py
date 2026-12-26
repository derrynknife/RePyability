"""How many failures, and how many changes on a warning, a part inspected
at given times has in each of a run of windows from its state now, and in
all of them: the chance of every pair of numbers (UC-104 of
``repyability/schedule/README.md``).

The model and its grid are ``_inspection_window``'s (UC-90), which gives
the expected numbers: a part shows a warning ``X`` (the P-F interval)
before it fails, an inspection while it shows finds it with chance ``p``
and the part is changed for a new one then, and a part whose warning none
finds fails and is replaced then.

So the part is renewed at an inspection or by a failure (in a cell of the
grid), and the part put in there next at a later one, or by a failure later
in the same cell, with the chances ``_Chances`` gives: the inspections and
the cells are the events of ``_renewal_chain``'s chain, the changes on a
warning its planned renewals, and the expected numbers of each are UC-90's.
The cells are cut at the inspections, at each plus ``X`` and at the windows'
ends, so that every link is exact but for where in a cell its new parts are
taken.

**An inspection at a window's edge** is in the window ``_at_times`` says.
"""

from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

from repyability.maintenance._at_times import AtTimes, in_windows
from repyability.maintenance._dead_on_arrival import working
from repyability.maintenance._decisions import _survival_at
from repyability.maintenance._inspection_window import (
    _Chances,
    _edges,
    _grid,
    _in_order,
    _solve,
    _soon,
)
from repyability.maintenance._renewal_chain import Chain, counted_chain
from repyability.maintenance._window_cost import _Counted, windows
from repyability.utils import checks


def check_inspection(pf_interval, detection_probability, found_cost) -> None:
    """What an inspection for a warning is given by: its P-F interval, its
    chance of finding the warning and what a change on one costs."""
    checks.finite(pf_interval, "pf_interval", strict=True)
    p = checks.finite(detection_probability, "detection_probability")
    if not 0.0 < p <= 1.0:
        raise ValueError(
            "detection_probability is a probability, more than 0 and "
            f"at most 1; got {detection_probability!r}."
        )
    if found_cost is not None:
        checks.finite(found_cost, "found_cost")


@dataclass(frozen=True)
class InspectionRounds(AtTimes):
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

    pf_interval: float = field(kw_only=True)
    detection_probability: float = field(default=1.0, kw_only=True)
    found_cost: Optional[float] = field(default=None, kw_only=True)

    _POLICY = "on condition"
    _TIMES = (
        "times must be the inspections' times from now, increasing, each at "
        "least 0"
    )
    _ALONE = (
        "An inspected part is replaced when an inspection finds its "
        "warning, and when it fails: give it no every, resets, "
        "since_renewal or calendar."
    )

    def _bends(self) -> np.ndarray:
        # (And so long after each that a part it was changed for would fail.)
        times = np.array(self.times)
        return np.append(times, times + self.pf_interval)

    def __post_init__(self) -> None:
        super().__post_init__()
        check_inspection(
            self.pf_interval, self.detection_probability, self.found_cost
        )

    @staticmethod
    def _in_order(gaps: np.ndarray) -> bool:
        return bool(np.all(gaps > 0.0))

    def _price(self, part) -> float:
        price = self.found_cost
        if price is None:
            price = getattr(part, "cp", None)
        if price is None:
            raise ValueError(
                "No price for a change on a warning: give InspectionRounds "
                "found_cost=, or the NonRepairable planned_cost=."
            )
        return float(price)


def _chain(
    model,
    ages: List[float],
    rounds: np.ndarray,
    pf: float,
    p: float,
    edges: np.ndarray,
) -> Chain:
    """The renewals of a part from ``ages`` old at the start (one of them
    or another: each its own part), on the cells between ``edges``."""
    longest = float(max(ages) + edges[-1])
    chances = _Chances(model, rounds, pf, p, longest)
    starts, size = len(ages), rounds.size + edges.size - 1
    links = np.zeros((starts + size, size))
    # Each part's start (put in ``age`` before it), then each event: when a
    # part put in there is, the first inspection it meets, and its life's
    # conditioning.
    s = np.concatenate([-np.asarray(ages, float), np.empty(size)])
    after = np.zeros(starts + size, dtype=int)
    scale = np.ones(starts + size)
    scale[:starts] = 1.0 / _survival_at(model, ages)
    failed = np.zeros(size, dtype=bool)
    # What is told of the parts at the last cell's end, the next one's start.
    told = np.empty(0)
    for e, (met, j) in enumerate(_in_order(rounds, edges)):
        n = starts + e
        if j is None:
            links[:n, e] = p * chances.shows(met, s[:n], after[:n])
            s[n], after[n] = rounds[met], met + 1
        else:
            a, b = edges[j], edges[j + 1]
            begun = np.append(told, chances.by(a, s[told.size : n]))
            told = chances.by(b, s[:n])
            links[:n, e] = chances.fails(
                met, a, b, s[:n], after[:n], begun, told
            )
            # The cell's own new parts, from its middle on.
            s[n], after[n] = 0.5 * (a + b), met
            links[n, e] = chances.fails_at_once(b - s[n])
            failed[e] = True
    links *= scale[:, None]
    return Chain(links[:starts], links[starts:], failed)


def counted_inspected(
    part, plans, edges: np.ndarray, whole: bool
) -> Iterator[List[_Counted]]:
    """The counts in each window between ``edges`` (and, with ``whole``, in
    all of them, last) of a part inspected as ``plans`` have it, from each
    plan's age: as ``_window_cost.counted``."""
    rounds = plans[0].at
    pf, p = float(rounds.pf_interval), float(rounds.detection_probability)
    ages = [plan.age for plan in plans]
    before = rounds._before(edges)
    times = np.array(rounds.times[: before[-1]], float)
    span = float(edges[-1])
    model = working(part.reliability)
    soon = _soon(model, np.append(-np.unique(ages)[::-1], times), span)
    cuts, steps = _grid(model, ages, times, span, pf, np.append(edges, soon))
    renewals = 0.0
    for age in ages:
        once = _solve(model, age, times, span, pf, p, _edges(cuts, steps))
        renewals = max(renewals, once.failed[-1] + once.found.sum())

    def chain(steps: np.ndarray) -> Tuple[Chain, np.ndarray]:
        cells = _edges(cuts, steps)
        # The events before each of the windows' edges: its cells, and its
        # inspections.
        ends = np.searchsorted(cells[1:], edges, side="right") + before
        return _chain(model, ages, times, pf, p, cells), ends

    yield from counted_chain(
        chain,
        steps,
        times.size,
        renewals,
        windows(range(edges.size), whole),
        part.reliability,
        f"{times.size} inspections and {edges.size - 1} windows",
    )


def simulated_inspected(
    plan,
    edges: np.ndarray,
    draw: Callable,
    tally: Callable,
    put_in: Callable,
    mc_samples: int,
    cu: float,
    cp: float,
    rng,
) -> Tuple[np.ndarray, np.ndarray]:
    """``_window_cost._simulate`` of an inspected part: each cycle ends at
    the first inspection that finds its warning, or in a failure."""
    rounds = plan.at
    before = rounds._before(edges)
    times = np.array(rounds.times[: before[-1]], float)
    # Each inspection plus the P-F interval, as the numerical route has it.
    ends_of = times + float(rounds.pf_interval)
    window = in_windows(before)
    horizon = float(edges[-1])
    failures = np.zeros((len(edges) - 1, mc_samples), dtype=int)
    changes = np.zeros((len(edges) - 1, mc_samples), dtype=int)
    fails = draw(mc_samples, True)
    meets = np.zeros(mc_samples, dtype=int)
    active = np.arange(mc_samples)
    if plan.age == 0.0:
        put_in(failures, active, np.zeros(mc_samples), meets.copy())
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
        put_in(failures, active[failed], f[failed])
        put_in(failures, active[found], times[at], window[at], at)
        when = f.copy()
        when[found] = times[at]
        meets[active] = np.searchsorted(times, when, "right")
        on = found | failed
        active, when = active[on], when[on]
        fails[active] = when + draw(len(active), False)
    return failures, changes
