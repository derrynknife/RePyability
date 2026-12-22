"""How many failures and planned replacements fall in each of a run of
windows, for a part or a fleet of like parts (UC-98 of this package's
``README.md``).

**One part.** The counts are those ``cost_distribution`` and
``cost_by_window`` price, from the one function that works them out
(``_window_cost.counted``): no price is needed for them.

**A fleet** is independent units of one life on one policy, each from a
state of its own (its age and, under block replacement, how far it is
into the interval). Its counts are the units' added up, so their joint
distribution is the convolution of the units'. Units in one state are
worked out once and put together by repeated squaring, then the states'
sums two by two; all the states are worked out on one grid, so that they
share the cycles of new parts.

**What is kept.** A convolution by FFT is rounded by about 1e-16 of the
largest chances everywhere in its table: nothing to a chance that
matters, everything to a tail's own digits. So after each convolution the
counts at either end of the failures, and of the planned replacements,
whose chance is together below ``_TAIL`` (1e-13, far above that rounding)
are left out. A table is then as large as the counts vary, not as the
counts are large, and ``failures`` and ``planned`` say which counts its
rows and columns stand for. The expected numbers are the units' own,
added up, from before anything is left out.

**Precision.** The units' counts are worked out on a grid and on one twice
as coarse, and both are put together: ``precision`` is the largest change
of any chance in the fleet's table, plus the chance the table leaves out.

**Simulated**, each unit's histories are drawn in turn, seeded once, and
added up, simulation by simulation.
"""

from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.maintenance._site_policy import _PART
from repyability.maintenance._window_cost import (
    _TAIL,
    LEVELS,
    _check_part,
    _Counted,
    _level,
    _percentile,
    _Plan,
    _plan,
    _route,
    counted,
    histories,
    repeated,
    shares,
)
from repyability.rbd.results import _ResultMapping
from repyability.utils import checks


@dataclass
class CountDistribution(_ResultMapping):
    """How many failures and planned replacements a window can have, for a
    part or a fleet of like parts: one of the windows of a
    [`WindowCounts`][repyability.WindowCounts].

    ``probabilities[r, c]`` is the chance of exactly ``failures[r]``
    failures and ``planned[c]`` planned replacements. Every failure is met
    by a replacement, so ``replacements``, the two together, is how many
    units are used. Counts left out, at either end, have a chance together
    below 1e-13 each time units are added up (it is in ``precision``).

    Attributes
    ----------
    start : float
        When the window starts, from now.
    window : float
        The window's length.
    units : int
        The number of units counted.
    failures : numpy.ndarray
        The numbers of failures the rows of ``probabilities`` stand for.
    planned : numpy.ndarray
        The numbers of planned replacements its columns stand for.
    replacements : numpy.ndarray
        The numbers of replacements in all (failures and planned) that
        ``replacement_probabilities`` stands for.
    probabilities : numpy.ndarray
        The chance of each number of failures (rows) and of planned
        replacements (columns).
    failure_probabilities : numpy.ndarray
        The chance of each of ``failures``.
    planned_probabilities : numpy.ndarray
        The chance of each of ``planned``.
    replacement_probabilities : numpy.ndarray
        The chance of each of ``replacements``.
    expected_failures : float
        The expected number of failures.
    expected_planned : float
        The expected number of planned replacements.
    expected_replacements : float
        The expected number of the two together.
    levels : tuple of float
        The percentiles given, from 0 to 100.
    failure_percentiles : numpy.ndarray
        The number of failures at each of ``levels``: the least not
        exceeded with at least that chance.
    planned_percentiles : numpy.ndarray
        The number of planned replacements at each of ``levels``.
    replacement_percentiles : numpy.ndarray
        The number of the two together at each of ``levels`` (not the sum
        of the other two: they vary together).
    expected_by_kind : dict or None
        For a calendar policy, the expected number of planned replacements
        of each kind (an opportunity's name, ``"anytime"`` for a day with
        none); None otherwise. The counts are of every kind together.
    precision : float or None
        For the numerical route, the largest error of any probability
        (estimated, see the guide); None when simulated.

    Examples
    --------
    See
    [`NonRepairable.counts_by_window`][repyability.NonRepairable.counts_by_window].
    """

    start: float
    window: float
    units: int
    failures: np.ndarray
    planned: np.ndarray
    replacements: np.ndarray
    probabilities: np.ndarray
    failure_probabilities: np.ndarray
    planned_probabilities: np.ndarray
    replacement_probabilities: np.ndarray
    expected_failures: float
    expected_planned: float
    expected_replacements: float
    levels: Tuple[float, ...]
    failure_percentiles: np.ndarray
    planned_percentiles: np.ndarray
    replacement_percentiles: np.ndarray
    expected_by_kind: Optional[Dict[str, float]]
    precision: Optional[float]

    def __repr__(self) -> str:
        # A summary: each count's chance is in the arrays.
        return (
            f"CountDistribution(start={self.start:g}, "
            f"window={self.window:g}, units={self.units}, "
            f"expected_failures={self.expected_failures:.6g}, "
            f"expected_planned={self.expected_planned:.6g}, "
            f"levels={self.levels}, "
            f"failure_percentiles={self.failure_percentiles.tolist()}, "
            f"planned_percentiles={self.planned_percentiles.tolist()}, "
            "replacement_percentiles="
            f"{self.replacement_percentiles.tolist()})"
        )


@dataclass
class WindowCounts(_ResultMapping):
    """How many failures and planned replacements a part, or a fleet of
    like parts, has in each of a run of consecutive windows from its state
    now: returned by
    [`NonRepairable.counts_by_window`][repyability.NonRepairable.counts_by_window].

    Each window's numbers are its own (not a running total), worked out
    through every earlier window. The expected numbers add up over the
    windows; the percentiles do not, so ``total`` is the whole span's own
    distribution.

    Attributes
    ----------
    starts : numpy.ndarray
        Each window's start, from now.
    ends : numpy.ndarray
        Each window's end.
    policy : str
        ``"run to failure"``, ``"age replacement"``, ``"block
        replacement"`` or ``"calendar"``.
    units : int
        The number of units in the fleet (1 for a part).
    method : str
        ``"numerical"`` or ``"simulated"``.
    windows : list of CountDistribution
        Each window's distribution of counts.
    expected_failures : numpy.ndarray
        Each window's expected number of failures.
    expected_planned : numpy.ndarray
        Each window's expected number of planned replacements.
    expected_replacements : numpy.ndarray
        Each window's expected number of the two together.
    levels : tuple of float
        The percentiles given, from 0 to 100.
    failure_percentiles : numpy.ndarray
        Each window's number of failures at each of ``levels``, shape
        ``(windows, len(levels))``.
    planned_percentiles : numpy.ndarray
        Each window's number of planned replacements at each of ``levels``.
    replacement_percentiles : numpy.ndarray
        Each window's number of the two together at each of ``levels``.
    total : CountDistribution
        The whole span's, from now to the last end.
    precision : float or None
        The largest ``precision`` of the windows and the total (the
        numerical route), or None.
    n_simulations : int or None
        The number of simulations, or None.

    Examples
    --------
    See
    [`NonRepairable.counts_by_window`][repyability.NonRepairable.counts_by_window].
    """

    starts: np.ndarray
    ends: np.ndarray
    policy: str
    units: int
    method: str
    windows: List[CountDistribution]
    expected_failures: np.ndarray
    expected_planned: np.ndarray
    expected_replacements: np.ndarray
    levels: Tuple[float, ...]
    failure_percentiles: np.ndarray
    planned_percentiles: np.ndarray
    replacement_percentiles: np.ndarray
    total: CountDistribution
    precision: Optional[float]
    n_simulations: Optional[int]


# -- the fleet's states -------------------------------------------------------


def _for_each(value, name: str, groups: int) -> list:
    """``value`` for each of the fleet's groups: one for all, or a list of
    one for each."""
    if np.ndim(value) == 0:
        return [value] * groups
    values = checks.real_array(value, name)
    if values.shape != (groups,):
        raise ValueError(
            f"{name} must be one number, or a list with one for each age "
            f"({groups} here); got {value!r}."
        )
    return values.tolist()


def _fleet(
    part, every, resets, age, units, since_renewal, calendar
) -> List[Tuple[_Plan, int]]:
    """The states the units are in, each once, with how many are in it."""
    ages = [age]
    if np.ndim(age) > 0:
        ages = checks.real_array(age, "age").tolist()
        if np.ndim(age) > 1 or not ages:
            raise ValueError(
                "age must be a number, or a list of them (one for each "
                f"group of like units); got {age!r}."
            )
    numbers = [
        checks.whole_number(number, "units", 0)
        for number in _for_each(units, "units", len(ages))
    ]
    if sum(numbers) == 0:
        raise ValueError(f"units must count one unit at least; got {units!r}.")
    sinces = _for_each(since_renewal, "since_renewal", len(ages))
    plans: Dict[Tuple[float, float], _Plan] = {}
    inside: Dict[Tuple[float, float], int] = {}
    for one_age, since, number in zip(ages, sinces, numbers):
        plan = _plan(part, every, resets, one_age, since, calendar, False)
        state = (plan.age, plan.since or 0.0)
        plans[state] = plan
        inside[state] = inside.get(state, 0) + number
    return [(plans[s], inside[s]) for s in sorted(plans) if inside[s] > 0]


# -- units added up -----------------------------------------------------------


class _Table(NamedTuple):
    """Units' counts together: the chance of each, on the grid and on one
    twice as coarse (the first axis), a row for each number of failures
    from ``first[0]`` and a column for each number of planned replacements
    from ``first[1]``."""

    chances: np.ndarray
    first: Tuple[int, int] = (0, 0)


def _cut(table: _Table) -> _Table:
    """``table`` without the counts at its ends whose chance is together
    below ``_TAIL`` at each."""
    P = table.chances[0]
    kept = []
    for chances in (P.sum(axis=1), P.sum(axis=0)):
        low = np.searchsorted(np.cumsum(chances), _TAIL)
        high = np.searchsorted(np.cumsum(chances[::-1]), _TAIL)
        kept.append(slice(int(low), len(chances) - int(high)))
    rows, columns = kept
    first = (table.first[0] + rows.start, table.first[1] + columns.start)
    return _Table(table.chances[:, rows, columns], first)


def _together(a: _Table, b: _Table) -> _Table:
    """Two independent groups' counts added up."""
    from scipy.signal import fftconvolve

    chances = fftconvolve(a.chances, b.chances, axes=(1, 2))
    first = (a.first[0] + b.first[0], a.first[1] + b.first[1])
    return _cut(_Table(np.maximum(chances, 0.0), first))


def _added_up(found: List[_Counted], numbers: List[int]) -> _Table:
    """The counts of ``numbers`` of units with each of the counts
    ``found``, all independent."""
    none = _Table(np.ones((2, 1, 1)))
    tables = [
        repeated(_Table(c.on_both_grids()), number, _together, none)
        for c, number in zip(found, numbers)
    ]
    while len(tables) > 1:
        pairs = zip(tables[::2], tables[1::2])
        left = tables[-1:] if len(tables) % 2 else []
        tables = [_together(a, b) for a, b in pairs] + left
    return tables[0]


# -- the answer ---------------------------------------------------------------


class _Found(NamedTuple):
    """A window's counts: ``P`` from ``first``, the expected numbers of
    failures and of planned replacements, those by kind (a calendar
    policy) and, worked out numerically, the precision."""

    P: np.ndarray
    first: Tuple[int, int]
    expected: Tuple[float, float]
    by_kind: Optional[Dict[str, float]]
    precision: Optional[float] = None


def _add(by_kind: dict, kind: str, expected) -> None:
    """Add to the expected number of a kind of planned replacement, under
    its opportunity's own name (to a policy on real dates, one with several
    shuts in its cycle is several)."""
    name = kind.split(_PART)[0]
    by_kind[name] = by_kind.get(name, 0.0) + expected


def _numerical(part, fleet, pairs) -> List[_Found]:
    numbers = [number for _, number in fleet]
    out = []
    for found in counted(part, [plan for plan, _ in fleet], pairs):
        failures, planned, dropped = 0.0, 0.0, 0.0
        by_kind: Dict[str, float] = {}
        for number, c in zip(numbers, found):
            rows, columns = c.P.shape
            failures += number * float(np.arange(rows) @ c.P.sum(axis=1))
            planned += number * float(np.arange(columns) @ c.P.sum(axis=0))
            dropped += number * c.dropped
            for kind, mean in c.expected_by_kind().items():
                _add(by_kind, kind, number * mean)
        table = _added_up(found, numbers)
        fine, coarse = table.chances
        precision = _Counted(fine, coarse, dropped).precision
        expected = (failures, planned)
        out.append(_Found(fine, table.first, expected, by_kind, precision))
    return out


def _simulated(part, fleet, edges, n: int, seed) -> List[_Found]:
    rng = np.random.default_rng(seed)
    failures = planned = np.zeros((len(edges), n), dtype=int)
    by_kind: Dict[str, np.ndarray] = {}
    for plan, number in fleet:
        for _ in range(number):
            f, j, kinds = histories(part, plan, edges, n, rng, True)
            failures, planned = failures + f, planned + j
            for kind, (_, counts) in (kinds or {}).items():
                _add(by_kind, kind, counts.mean(axis=1))
    out = []
    for w, (f, j) in enumerate(zip(failures, planned)):
        first = (int(f.min()), int(j.min()))
        kinds_in = {kind: float(each[w]) for kind, each in by_kind.items()}
        out.append(
            _Found(
                shares(f, j, first),
                first,
                (float(f.mean()), float(j.mean())),
                kinds_in,
            )
        )
    return out


def _distribution(start, end, units, found: _Found, levels, kinds):
    """A window's ``CountDistribution``; ``kinds``, every kind of planned
    replacement met in any window (a calendar policy)."""
    P, first = found.P, found.first
    failures = first[0] + np.arange(P.shape[0])
    planned = first[1] + np.arange(P.shape[1])
    by_failures, by_planned = P.sum(axis=1), P.sum(axis=0)
    together = np.add.outer(np.arange(P.shape[0]), np.arange(P.shape[1]))
    by_total = np.bincount(together.ravel(), weights=P.ravel())
    replacements = sum(first) + np.arange(len(by_total))

    def percentiles(counts, chances):
        return np.array([_percentile(counts, chances, q) for q in levels], int)

    by_kind = found.by_kind or {}
    return CountDistribution(
        float(start),
        float(end - start),
        units,
        failures,
        planned,
        replacements,
        P,
        by_failures,
        by_planned,
        by_total,
        found.expected[0],
        found.expected[1],
        found.expected[0] + found.expected[1],
        levels,
        percentiles(failures, by_failures),
        percentiles(planned, by_planned),
        percentiles(replacements, by_total),
        None if kinds is None else {k: by_kind.get(k, 0.0) for k in kinds},
        found.precision,
    )


def counts_by_window(
    part,
    ends=None,
    every=None,
    *,
    width=None,
    count=None,
    resets=None,
    age=0.0,
    units=1,
    since_renewal=None,
    calendar=None,
    levels=LEVELS,
    method: str = "exact",
    mc_samples=None,
    seed=None,
) -> WindowCounts:
    """The work of ``NonRepairable.counts_by_window`` (see there)."""
    from repyability.rbd._window_report import window_ends

    edges = np.concatenate([[0.0], window_ends(ends, width, count)])
    _check_part(part, priced=False)
    fleet = _fleet(part, every, resets, age, units, since_renewal, calendar)
    levels = tuple(_level(q) for q in np.atleast_1d(levels))
    n, seed = _route(method, mc_samples, seed)
    pairs = list(zip(edges[:-1], edges[1:])) + [(0.0, edges[-1])]
    if n is None:
        found = _numerical(part, fleet, pairs)
    else:
        found = _simulated(part, fleet, edges, n, seed)
    # (A dict keeps the kinds in the order the windows meet them.)
    kinds = None
    if calendar is not None:
        kinds = list(dict.fromkeys(k for f in found for k in f.by_kind or ()))
    in_all = sum(number for _, number in fleet)
    *windows, total = (
        _distribution(a, b, in_all, f, levels, kinds)
        for (a, b), f in zip(pairs, found)
    )
    precisions = [f.precision for f in found if f.precision is not None]
    return WindowCounts(
        edges[:-1],
        edges[1:],
        fleet[0][0].policy,
        in_all,
        "numerical" if n is None else "simulated",
        windows,
        np.array([w.expected_failures for w in windows]),
        np.array([w.expected_planned for w in windows]),
        np.array([w.expected_replacements for w in windows]),
        levels,
        np.array([w.failure_percentiles for w in windows]),
        np.array([w.planned_percentiles for w in windows]),
        np.array([w.replacement_percentiles for w in windows]),
        total,
        max(precisions) if precisions else None,
        n,
    )
