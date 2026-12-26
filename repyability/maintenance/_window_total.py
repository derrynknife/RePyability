"""What several independent parts' maintenance costs together in each of a
run of windows (UC-98 of this package's ``README.md``).

A part's cost in a window comes in steps: its ``CostDistribution`` has
every amount it can be, planned replacements included, with the chance of
each. The parts are independent, so the chance of a total is the product
of the parts' chances, summed over the ways of making it. The parts are
added one at a time, those with the fewest amounts first; equal totals are
one.

**Too many totals.** Prices with a common step give totals on that step: a
dozen parts priced in hundreds make some 1,600 likely ones over a year.
Prices with a small step give more, and those with none a total of its own
to nearly every combination, whose number multiplies with every part. So
of each part's own amounts, and of the totals after each sum (``_kept``):

- the least likely, those whose chances are together below ``_TAIL``, are
  left out (into ``precision``);
- at most ``_MOST_TOTALS`` of the others are kept as they are. Past that,
  those in one cell of a grid are put together at their mean, weighted by
  their chances, the cells as fine as leaves no more (``_cut``). They are as
  wide as a share of the amount (and of ``_LITTLE`` of the range, for the
  least): a percentile is to be right to a share of itself, and the grid
  spans every amount there is any chance of, far past most of them.

A sum takes every pair of amounts, at most ``_MOST_PAIRS``: where the totals
so far and a part's own make more, the totals are cut to as many as that
leaves (``_FEWEST`` at least), and then the part's.

``moved`` is the furthest any total was moved, the steps added up. It is a
bound, not an estimate: every total is within ``moved`` of the amount kept
for it, so no percentile is off by more than that, and 0 says that every
total was kept. ``share`` is the same as a share of the amount (and the least
of the range), so a percentile is off by no more than that share of itself:
more than ``_CLOSE`` is warned of.

The expected cost and the standard deviation are not the kept totals':
means add, and so do independent parts' variances, so both are the parts'
own, as are the expected failures and planned replacements.
"""

import math
import warnings
from dataclasses import dataclass
from functools import reduce
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.maintenance._window_cost import (
    _TAIL,
    LEVELS,
    CostDistribution,
    _above,
    _budget,
    _level,
    _merged,
    _percentile,
)
from repyability.maintenance._window_outcomes import WindowCosts
from repyability.rbd.results import _ResultMapping
from repyability.utils.wrappers import outside_level

#: The most distinct totals kept (see the module's docstring).
_MOST_TOTALS = 50_000
#: The fewest they are cut to before a sum.
_FEWEST = 5_000
#: The most pairs of amounts in one sum (some 80 bytes each at its peak).
_MOST_PAIRS = 5_000_000
#: The share of the range below which the cells of a grid grow no finer.
_LITTLE = 1e-3
#: A percentile that may be further off than this share of itself, by the
#: totals put together, is warned of.
_CLOSE = 1e-3


@dataclass
class TotalCostDistribution(_ResultMapping):
    """What several independent parts' maintenance costs together over a
    window: one of the windows of a
    [`TotalWindowCosts`][repyability.TotalWindowCosts].

    Attributes
    ----------
    start : float
        When the window starts, from now.
    window : float
        The window's length.
    costs : numpy.ndarray
        The totals the window can have, cheapest first: every one, or, of
        more than 50,000, close ones together at their mean (see
        ``moved``).
    cost_probabilities : numpy.ndarray
        The chance of each of ``costs``.
    mean : float
        The expected total cost.
    standard_deviation : float
        The total cost's standard deviation.
    expected_failures : float
        The expected number of failures, of all the parts.
    expected_planned : float
        The expected number of planned replacements, of all the parts.
    levels : tuple of float
        The percentiles of ``percentiles``, from 0 to 100.
    percentiles : numpy.ndarray
        The total cost at each of ``levels``: the least cost not exceeded
        with at least that chance.
    budget : float or None
        The budget given, if any.
    probability_above_budget : float or None
        The chance the total exceeds ``budget`` (give or take ``moved``).
    moved : float
        The furthest any total was moved to be put with others: no
        percentile is off by more. 0 when every total was kept.
    precision : float or None
        The parts' own ``precision``, added up, and the chance of the
        amounts left out as too unlikely (below 1e-13 each time, of each
        part's and after each is added); None when a part was simulated.
    standard_error : float or None
        The standard error of ``mean`` from the parts that were simulated;
        None when none was.

    Examples
    --------
    See [`total_cost_by_window`][repyability.total_cost_by_window].
    """

    start: float
    window: float
    costs: np.ndarray
    cost_probabilities: np.ndarray
    mean: float
    standard_deviation: float
    expected_failures: float
    expected_planned: float
    levels: Tuple[float, ...]
    percentiles: np.ndarray
    budget: Optional[float]
    probability_above_budget: Optional[float]
    moved: float
    precision: Optional[float]
    standard_error: Optional[float]

    def __repr__(self) -> str:
        # A summary: each total and its chance are in the arrays.
        parts = [
            f"start={self.start:g}",
            f"window={self.window:g}",
            f"mean={self.mean:.6g}",
            f"standard_deviation={self.standard_deviation:.6g}",
            f"levels={self.levels}",
            f"percentiles={self.percentiles.tolist()}",
        ]
        if self.budget is not None:
            chance = f"{self.probability_above_budget:.6g}"
            parts.append(f"budget={self.budget:g}")
            parts.append(f"probability_above_budget={chance}")
        parts.append(f"moved={self.moved:.3g}")
        return f"TotalCostDistribution({', '.join(parts)})"


@dataclass
class TotalWindowCosts(_ResultMapping):
    """What several independent parts' maintenance costs together in each
    of a run of consecutive windows: returned by
    [`total_cost_by_window`][repyability.total_cost_by_window].

    The expected costs add up over the parts and over the windows; the
    ranges add over neither, so each window's is worked out from the
    parts' distributions in it, and ``total`` from theirs over the whole
    span.

    Attributes
    ----------
    starts : numpy.ndarray
        Each window's start, from now.
    ends : numpy.ndarray
        Each window's end.
    parts : int
        The number of parts.
    method : str
        ``"numerical"``, or ``"simulated"`` when any part's costs were.
    windows : list of TotalCostDistribution
        Each window's distribution of the total cost.
    mean : numpy.ndarray
        Each window's expected total cost.
    standard_deviation : numpy.ndarray
        Each window's standard deviation of the total cost.
    expected_failures : numpy.ndarray
        Each window's expected number of failures, of all the parts.
    expected_planned : numpy.ndarray
        Each window's expected number of planned replacements, of all the
        parts.
    levels : tuple of float
        The percentiles of ``percentiles``.
    percentiles : numpy.ndarray
        Each window's total cost at each of ``levels``, shape ``(windows,
        len(levels))``.
    budget : float or None
        The budget given, if any.
    probability_above_budget : numpy.ndarray or None
        Each window's chance of costing more than ``budget``.
    total : TotalCostDistribution
        The whole span's, from now to the last end.
    moved : float
        The largest ``moved`` of the windows and the total.
    precision : float or None
        The largest ``precision`` of the windows and the total, or None
        when a part was simulated.

    Examples
    --------
    See [`total_cost_by_window`][repyability.total_cost_by_window].
    """

    starts: np.ndarray
    ends: np.ndarray
    parts: int
    method: str
    windows: List[TotalCostDistribution]
    mean: np.ndarray
    standard_deviation: np.ndarray
    expected_failures: np.ndarray
    expected_planned: np.ndarray
    levels: Tuple[float, ...]
    percentiles: np.ndarray
    budget: Optional[float]
    probability_above_budget: Optional[np.ndarray]
    total: TotalCostDistribution
    moved: float
    precision: Optional[float]


class _Spend(NamedTuple):
    """A distribution of cost: the amounts, cheapest first, the chance of
    each, and the furthest any was moved, in all and as a share of how far
    it is above the least (and of ``little``)."""

    amounts: np.ndarray
    chances: np.ndarray
    moved: float
    share: float
    little: float


def _kept(amounts, chances, moved=0.0, share=0.0, little=0.0) -> _Spend:
    """The amounts, moved before as given, without the least
    likely, whose chances are together below ``_TAIL``, and at most
    ``_MOST_TOTALS`` of the others."""
    order = np.argsort(chances, kind="stable")
    few = np.searchsorted(np.cumsum(chances[order]), _TAIL)
    likely = np.sort(order[few:])
    spend = _Spend(amounts[likely], chances[likely], moved, share, little)
    return _cut(spend, _MOST_TOTALS)


def _cut(spend: _Spend, most: int) -> _Spend:
    """At most ``most`` amounts: with more, those in one cell of a grid
    together at their mean, the grid as fine as leaves no more."""
    amounts, chances, moved, share, _ = spend
    if len(amounts) <= most:
        return spend
    above = amounts - amounts[0]
    little = _LITTLE * above[-1]
    # (Cells of one width here are each a share of the amount wide.)
    from_least = np.log1p(above / little)
    width = from_least[-1] / (most - 1)
    cells = finer = np.zeros(1, dtype=int)
    while len(finer) <= most:
        cells = finer  # where each cell starts
        finer = np.flatnonzero(
            np.diff(np.floor(from_least / width), prepend=-1.0)
        )
        width /= 2.0
    together = np.add.reduceat(chances, cells)
    means = np.add.reduceat(chances * amounts, cells) / together
    members = np.diff(np.append(cells, len(amounts)))
    by = np.abs(amounts - np.repeat(means, members))
    return _Spend(
        means,
        together,
        moved + float(by.max()),
        share + float((by / (above + little)).max()),
        max(spend.little, little),
    )


def _plus(a: _Spend, b: _Spend) -> _Spend:
    """What two independent parts cost together."""
    a = _cut(a, max(_MOST_PAIRS // len(b.amounts), _FEWEST))
    b = _cut(b, _MOST_PAIRS // len(a.amounts))
    amounts, chances = _merged(
        np.add.outer(a.amounts, b.amounts).ravel(),
        np.multiply.outer(a.chances, b.chances).ravel(),
    )
    return _kept(
        amounts,
        chances,
        a.moved + b.moved,
        a.share + b.share,
        max(a.little, b.little),
    )


def _total(
    found: List[CostDistribution], levels, budget
) -> TotalCostDistribution:
    """The parts' costs in one window, added up."""
    spends = [_kept(d.costs, d.cost_probabilities) for d in found]
    spends.sort(key=lambda spend: len(spend.amounts))
    costs, chances, moved, share, _ = reduce(_plus, spends)
    if share > _CLOSE:
        warnings.warn(
            f"Over the window of {found[0].window:g} from {found[0].start:g} "
            f"the parts' costs make more totals than the {_MOST_TOTALS:,} "
            f"kept, and a percentile may be up to {share:.2%} off (moved "
            "says how far any total was put from its own). Round the parts' "
            "prices to a common step, or add up fewer parts, for the exact "
            "ones.",
            stacklevel=outside_level(),
        )
    errors = [d.standard_error for d in found if d.standard_error is not None]
    precisions = [d.precision for d in found if d.precision is not None]
    precision = None
    if len(precisions) == len(found):
        given = math.prod(float(d.cost_probabilities.sum()) for d in found)
        left_out = max(given - float(chances.sum()), 0.0)
        precision = sum(precisions) + left_out
    return TotalCostDistribution(
        found[0].start,
        found[0].window,
        costs,
        chances,
        sum(d.mean for d in found),
        math.hypot(*(d.standard_deviation for d in found)),
        sum(d.expected_failures for d in found),
        sum(d.expected_planned for d in found),
        levels,
        np.array([_percentile(costs, chances, q) for q in levels]),
        budget,
        None if budget is None else _above(costs, chances, budget),
        moved,
        precision,
        math.hypot(*errors) if errors else None,
    )


def total_cost_by_window(
    parts, *, budget=None, levels=LEVELS
) -> TotalWindowCosts:
    """What several independent parts' maintenance costs together in each
    of a run of consecutive windows, and how widely that can vary.

    A machine's budget is for all its parts, and their ranges do not add
    up to its own: the sum of their 90th percentiles can be far above the
    machine's (not every part has a bad year at once) or below it (over a
    month each part may be unlikely to fail, while one of them failing is
    not so unlikely). From each part's own
    [`cost_by_window`][repyability.NonRepairable.cost_by_window], whatever
    its life, policy and prices, this gives the distribution of the total
    in each window and over the whole span, planned replacements and
    failures alike.

    Every total the parts can make is kept, up to 50,000 of them in a
    window (fewer where a part has hundreds of amounts of its own). A dozen
    parts can make more, unless their prices have a large step in common:
    those that lie closest together are then put at their
    mean, and ``moved`` is the furthest any was moved, so that no
    percentile is off by more; one that may be 0.1% off or more is warned
    of. How it is worked out: the
    [maintenance guide](../guide/maintenance.md).

    Parameters
    ----------
    parts : list of WindowCosts
        Each part's ``cost_by_window``, over the same windows. A part
        fitted twice is given twice: the two are independent. A part may
        have been simulated: its chances are then estimates, and so are
        the total's (``method`` is ``"simulated"`` and ``standard_error``
        carries the parts' own, taken as independent: give each part a
        seed of its own).
    budget : float, optional
        A budget for each window, for the chance it is exceeded.
    levels : array_like, optional
        The percentiles to report, from 0 to 100, by default 10, 50 and
        90.

    Returns
    -------
    TotalWindowCosts

    Raises
    ------
    TypeError
        If a part is not a ``WindowCosts``.
    ValueError
        If no part is given, or the parts' windows differ.

    Examples
    --------
    A seal run to failure and a belt replaced every six months, over two
    half years:

    >>> import surpyval as surv
    >>> from repyability import NonRepairable, total_cost_by_window
    >>> seal = NonRepairable(
    ...     surv.Weibull.from_params([9000.0, 1.4]), unplanned_cost=2150.0
    ... )
    >>> belt = NonRepairable(
    ...     surv.Weibull.from_params([6000.0, 3.5]),
    ...     planned_cost=180.0, unplanned_cost=1250.0,
    ... )
    >>> ends = [4380.0, 8760.0]
    >>> spend = total_cost_by_window(
    ...     [
    ...         seal.cost_by_window(ends, age=2500.0),
    ...         belt.cost_by_window(ends, 4380.0, resets=False, age=1000.0),
    ...     ],
    ...     budget=4000.0,
    ... )
    >>> [round(float(m), 2) for m in spend.mean]
    [1540.07, 1654.85]
    >>> spend.total.percentiles.tolist()
    [360.0, 2510.0, 5910.0]
    >>> round(spend.total.probability_above_budget, 4), spend.moved
    (0.2754, 0.0)
    """
    parts = list(parts)
    if not parts:
        raise ValueError("Give the cost_by_window of one part at least.")
    for part in parts:
        if not isinstance(part, WindowCosts):
            raise TypeError(
                "parts must be each part's costs by window, the WindowCosts "
                f"of NonRepairable.cost_by_window; got {part!r}."
            )
    first = parts[0]
    for k, part in enumerate(parts):
        if part.ends.shape != first.ends.shape or not np.allclose(
            part.ends, first.ends, rtol=1e-9, atol=0.0
        ):
            raise ValueError(
                "The parts must be worked out over the same windows: those "
                f"of parts[{k}] end at {part.ends.tolist()}, those of "
                f"parts[0] at {first.ends.tolist()}."
            )
    levels = tuple(_level(q) for q in np.atleast_1d(levels))
    if budget is not None:
        budget = _budget(budget)
    windows = [
        _total(list(found), levels, budget)
        for found in zip(*(part.windows for part in parts))
    ]
    total = _total([part.total for part in parts], levels, budget)
    found = windows + [total]
    precisions = [w.precision for w in found if w.precision is not None]
    simulated = any(part.method == "simulated" for part in parts)
    return TotalWindowCosts(
        first.starts,
        first.ends,
        len(parts),
        "simulated" if simulated else "numerical",
        windows,
        np.array([w.mean for w in windows]),
        np.array([w.standard_deviation for w in windows]),
        np.array([w.expected_failures for w in windows]),
        np.array([w.expected_planned for w in windows]),
        levels,
        np.array([w.percentiles for w in windows]),
        budget,
        (
            None
            if budget is None
            else np.array([w.probability_above_budget for w in windows])
        ),
        total,
        max(w.moved for w in found),
        max(precisions) if precisions else None,
    )
