"""Point availability from all new at time 0, by the renewal equation.

A repairable unit starts new at 0 and runs until it fails or, under age
replacement, reaches its replacement age. It is then repaired (or
maintained) for a random time, after which it is as good as new, and so on:
its up and down periods form an alternating renewal process. Its point
availability ``A(t)``, the probability that it is up at ``t``, follows from
the distributions of those periods alone. Units that fail and are repaired
independently of each other are up or down independently at every ``t``, so
a system's point availability is its structure function evaluated exactly
at its units' (see ``RepairableRBD.point_availability``).

``unit_curve`` computes ``A(t)`` on a grid ``t_k = k h``:

- Every distribution becomes a measure on the grid that keeps each cell's
  mass and mean: a cell's mass is split between its two ends in proportion
  to where its mean falls. Sums of independent times are then exact
  convolutions of such measures, and keep every cell's mass and mean.
- The unit's renewals (its starts as new) solve ``u = delta_0 + u * c``,
  ``c`` the measure of a cycle (an up period and the down period after it),
  by inverting the power series ``1 - c`` (Newton's iteration, with FFT
  products): ``O(n log n)``. Those after 0 are ``c * (1 - c)^-1``, never
  ``(1 - c)^-1`` less its 1, so that their rounding is of the renewals
  (their largest), not of 1. A cycle's atom at 0, ``a0`` (a unit dead on
  arrival, replaced in no time), is taken out: each start is ``1 / (1 -
  a0)`` units at that
  instant, and the rest of the cycle is ``(c - a0 delta_0) / (1 - a0)``;
  from new, the units at 0 are the first unit's, at that weight.
- The unit is down at ``t`` if a down period started at some ``s <= t`` and
  lasts longer than ``t - s``. For the first unit that start is taken from
  the continuous distribution of its up time (a linear density in each cell,
  with the cell's mass and mean), and for later units from the measure
  above, spread back by hat functions; either way it is integrated exactly
  against the down time's survival function. So down times far shorter
  than the grid's step (hours of repair between years of running) cost
  nothing in accuracy. The curve keeps that probability itself, not one
  less it, so that a small one keeps its digits.
- The integrals over cells are Gauss-Legendre, on cells split at each
  distribution's quantiles: a distribution concentrated inside one cell (a
  short repair) is integrated as finely as a long one.
- The down periods that start at a known time -- the repair of a unit dead
  on arrival, at 0, the first unit's repair after a failure at an exact
  time (an exact lifetime), and its preventive maintenance, at its
  replacement age -- are kept out of the grid (a ``GridCurve``'s dips):
  their survival functions are exact at any time, however short they are.

- The curve from when the unit can first fail (0, or the end of a life's
  offset) is worked out again on *early grids*, each a quarter
  of the step of the one before, down to a step that resolves the repair
  time and the first bends of the life (``unit_curve``): a grid sized by
  the life has steps in which a repair many times shorter starts and ends,
  and was 1e-5 off within its first steps.
- Between the grid's points the curve is read as the equation has it there
  (``GridCurve._grid_down``), not on a line, off by an eighth of its bend
  over a step: as the parabola through a cell's two ends that has the
  cell's own integral (below), and the first unit's failures, known at any
  time, by their own CDF. In the cell the unit can first fail in the units
  down are those that have failed in it, for the share of them still down,
  so that a probability that starts from 0 keeps its digits however soon it
  is asked for. Where what is down at a point is back well within a step (at
  a replacement age), that parabola would fall below 0: the probability
  falls from the point instead, over the width that keeps the integral. A
  probability, its integral and one less it are then one reading.

The error falls as the square of the step. With the default of 1,000 steps
over a unit's typical up time it is about 1e-9 past the early grids and
1e-8 within them; a mission average over more than a few steps is exact
to about 1e-8, and the long-run value is reached to about 1e-12. The
expected failures are exact to about 1e-7: a sum of times on the grid is
spread a little wider than the times are (by a sixth of a step squared
for each), which moves the count of renewals by that over twice the
cycle's mean squared.

A unit's downtime over a window (``GridCurve.downtime``) is the integral
of its probability of being down as it is read between the points. Over a
whole cell that is the equation's own, exactly (product integration,
#685): its terms -- each point's later failures spread over its hat, the
first unit's at a linear density in each cell -- against the down time's
survival function, integrated over the cell (``_lag_kernels``); the
trapezoid of the values at the points was under by ``h^2 lam / 12``. Over
the part of a cell a window ends in, it is by quadrature of the reading.
So a system's downtime, integrated from its units' curves, is its units'
own.

Under age replacement, the units that each reach their replacement age are
maintained at nearly fixed times too: the ``n``-th after the first at
``(n + 1) age`` plus ``n`` maintenance times. Those dips are kept out of
the grid as well (``ChainDips``), on fine grids of their own, and finer
ones from where each starts: a maintenance starts as one is due, and may
be over soon after, so the curve bends there as at its start. So do the
failures and repairs of the unit put in as each is over, which are kept out
of the grid too, by the unit's own curve from when it is put in
(``_on_schedule``), and so is the maintenance of those that have failed once
since 0. What follows from a second failure falls at times spread over the
lives, which the grid holds.

A unit under block replacement is followed interval by interval instead
(``_block_replacement.block_availability``, a ``BlockCurve``), a unit
with hidden failures by its closed form (an ``InspectionCurve``), and a
unit minimally repaired by its life's cumulative hazard, exactly in no
time and on a grid of its operating age where its repairs take time (see
``_minimal_repair``). Every
curve is constant (``period`` None) or repeats with ``period`` after
``settle``, which is what lets a mission average over many years integrate
one period and repeat it.

Asked to (``counts``), a curve also counts the unit's expected events from
new (``events``): its failures, planned outages, corrective and preventive
actions and inspections before each time. The first unit's failures come
from its life's distribution, exactly; the later units' from the renewals'
lattice against the life's exact CDF, at the grid's points, which is exact
to the square of the step (about 1e-8 for a repair some hundreds of steps
long). Between the points a count is the parabola through the cell's ends
with, at its end, the rate the renewals' own lattice has there
(``_bends``), so that it is as close there as at them, and never falls; in
the first cell, the units' own CDF. Events at exact times are kept apart
(``atoms``): a unit dead on arrival at 0, the failures of an exact
lifetime, and the preventive maintenance of the units that each reach
their replacement age, one after another, at ``(n + 1) age`` plus ``n``
maintenance times (exactly for a fixed or no maintenance time, from the
sum's distribution on ``ChainDips``' fine grid otherwise). Past the grid's
end the counts grow at their long-run rates.

A curve that counts its failures also says how fast the unit fails at each
time (``intensity``): what is put into service at an exact time, the first
unit among it, at its life's density since then, and the rest at the rate
of the renewals' lattice (``FailureIntensity``). A failure at an exact time
has no rate, and is left to ``atoms``.

A unit that degrades through stages (``stages``) is in stage ``j`` at ``t``
if its first unit is, by its age, or a unit put into service at ``s`` is,
by its age ``t - s``: the renewals against the probability of being in the
stage at each age, as for the failures, on a line between the grid's
points; past the grid's end, the long-run shares of the up time.
"""

import copy
import heapq
import math
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from functools import cache, cached_property, partial
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from repyability.utils.roots import last_within
from repyability.utils.vectors import (
    ROUNDED,
    WITHIN,
    just_after,
    just_before,
    on_dates,
    since_dates,
)

from ._first_cells import _CELLS, _Time, first_cells
from ._kept_in_service import Kept, Leaving, PutIn
from ._model_utils import MODEL_ERRORS, never_fails

_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
#: The rule a down time's survival function is integrated by from any time to
#: its next quantile (``Remaining``).
_REMAINING = np.polynomial.legendre.leggauss(8)

#: Fine-grid steps per standard deviation of the time a preventive
#: maintenance takes, for a unit's later maintenance under age replacement
#: (see ``ChainDips``), and the cells of a sum of such times on that grid
#: past which its step doubles, as soon as twice the step tells it as well.
_CHAIN_STEPS = 40
_CHAIN_POINTS = 4096
#: The finer grids from the least such a sum can be: each of the step of the
#: one before it over ``_CHAIN_RATIO``, and ``_EARLY_STEPS`` steps long,
#: until a maintenance is over within ``_CHAIN_FIRST`` steps, which a cubic
#: may not follow the first small chances between, with a chance of at most
#: ``_CHAIN_SOON`` (``_CHAIN_GRIDS`` of them at most: over the steps of a
#: finer one, few times are told apart. What starts as a small power of the
#: time is far from over by then).
_CHAIN_RATIO = 4
_CHAIN_FIRST = 16
_CHAIN_SOON = 1e-12
#: How far from a power of the time since its start the first ``_CHAIN_FIRST``
#: steps of a grid may go, as a part of what they add, for a rate to be read
#: on it: what of that is their rounding is four times less on each grid than
#: on the finer one before it. (Or on the first that is off by no more than
#: four times what one of the next few is: that is how it starts.)
_EVENLY = 1e-5
_CHAIN_GRIDS = 24
#: The parts of a finer grid up to where it is read, from the one before it
#: on: each to twice it (see ``_Nested.knots``).
_HALVED = 2.0 ** np.arange(-4, 1)
#: The most values the dips of one unit may keep (its fine grids).
_CHAIN_VALUES = 2**24
#: Of a sum of a unit's maintenance times and those until one that is not dead
#: on arrival is in: the steps across what a repair's end is spread over, and
#: the most across the wider of the two times (or, of one alone, of what is
#: asked for of it).
_DEAD_STEPS = 16
_CHAIN_MOST = 2**14
#: The parts of the first cell a time can be over in that it is integrated
#: over there.
_FIRST_CELL = 0.5 ** np.arange(1, 25)
#: How many of the units that have failed by a time in the first cell they can
#: fail in had by the middle of each of so many equal parts of them.
_HALFWAY = (np.arange(8) + 0.5) / 8
#: How closely such a grid reads what is left of a down time that a unit
#: starts in, between its points, if it may (``_followed``), and a sum of
#: maintenance times at twice its step (``ChainDips``).
_START_CLOSE = 1e-8
#: The parts a sum of those times is taken in, for what follows from the
#: units put in as each maintenance is over: the shares of them that are over
#: by the end of each. They are ever smaller towards both ends: as few as are
#: over yet, or still under way, the parts then ending are no larger, so that
#: what is off by a part is beside them (or under 1e-15, soon after 0).
_CHAIN_PARTS = np.concatenate(
    [
        [0.0],
        0.1 * 0.85 ** np.arange(200, 0, -1.0),
        np.linspace(0.1, 0.9, 33),
        1.0 - 0.1 * 0.85 ** np.arange(1, 145),
        [1.0],
    ]
)
#: How much of a part may be over by any time in it, or not, against what an
#: even change of how likely each time in it is makes it, or it is cut in two
#: (it is far more where few follow many, as between two kinds of repairs,
#: wherever in the part they do): how likely each is is then off by some ten
#: times as much. Not what rounding may make of it: a part's mean is told by a
#: difference of two integrals, each good to about this much of itself.
_AMISS = 1e-4
_INTEGRAL_DIGITS = 1e-14
#: A chance that is as good as none: past the digits of the chances, up to 1,
#: that it is added to.
_NEVER = 1e-18
#: The chance that a unit is still down for being dead on arrival, again and
#: again, below which it is as good as none.
_NEXT_TO_NONE = 1e-12
#: A lifetime that ends at up to this many exact times (an exact lifetime,
#: say) has the first unit's failures at them kept as dips.
_MAX_ATOMS = 16

#: An early grid (see ``unit_curve``): its step is the grid's before it
#: over ``_EARLY_RATIO``, and it has ``_EARLY_STEPS`` steps, or as many
#: as reach where the grid before it is fine enough (``_EARLY_MOST`` at
#: most). The grids go on until the repair time's width is
#: ``_REPAIR_STEPS`` steps, and the curve bends by no more than
#: ``_EARLY_ERROR`` across a step as a repair starts and ends (``_fine``;
#: for a fixed repair time, until that is ``_FIXED_STEPS`` steps, on the
#: grid's points), and the first unit's failure time is linear across
#: each of the first ``_BEND_CELLS`` cells to ``_EARLY_BEND``, and so is
#: that of those put in at once as it fails (``_bend_again``); at most
#: ``_EARLY_GRIDS`` of them. A unit down at 0 has them (at most
#: ``_EARLY_GRIDS_DOWN``) until what it may do once back is under
#: ``_EARLY_CHANCE`` (``_failing_again``).
_EARLY_RATIO = 4
_EARLY_STEPS = 1024
_EARLY_MOST = 2**14
_EARLY_ERROR = 1e-8
_REPAIR_STEPS = 64
_FIXED_STEPS = 4
_BEND_CELLS = 8
_EARLY_BEND = 1e-9
_EARLY_GRIDS = 10
_EARLY_GRIDS_DOWN = 48
_EARLY_CHANCE = 1e-15
#: Under age replacement, what a unit put in at a multiple of the age does
#: within a step of it is not told from what it does a step before or after
#: (``soon_step``). The grid's step is halved until a new unit fails within one
#: with a chance of ``_SOON_TWICE`` at most, or of ``_SOON`` where a repair
#: takes less than ``_SOON_REPAIR`` steps; but to no less than a
#: ``_SOON_MOST``-th of itself, nor to more than ``_SOON_POINTS`` points.
_SOON_TWICE = 0.025
_SOON = 1e-3
_SOON_REPAIR = 8
_SOON_MOST = 256
_SOON_POINTS = 2**19
#: A curve on a grid is differenced over no more than this share of the time
#: since its first unit can first fail, from when it bends as any power of it
#: (``GridCurve.derivative``).
_NEAR_KINK = 1e-3
#: The share of the repairs that end at one exact time from which the grid has
#: the first unit's back then as they come (``GridCurve._turns``).
_TURNS = 0.01
#: The steps over which a density is differenced are no shorter than so many
#: roundings of the time.
_FEW = 8.0
#: How soon after the least that a time can be, as a share of how much later
#: its median is, it is asked whether it turns there (``_suddenly_from``).
_EARLIEST = 1e-3
#: The least that a time can be counts from this share of its median on.
_SLIGHT = 1e-6
#: How a time begins to be over is read once this share of them is, and so
#: many roundings of the least that it can be after that.
_FIRST_OVER, _FIRST_TOLD = 1e-9, 2.0**16

#: The least normal number: a probability below it has lost its digits.
_LEAST = float(np.finfo(float).tiny)
#: The times the first cell is halved towards 0 to integrate a curve's
#: reading there (``GridCurve._part``).
_HALVES = 32
#: The most parts a replacement age and a fixed repair time are whole
#: multiples of, for a grid to have both on its points (``on_grid``).
_COMMON = 64

#: The probabilities whose quantiles split the grid's cells for the
#: integrals: finely in both tails.
_KNOT_PROBABILITIES = np.concatenate(
    [
        10.0 ** -np.arange(15, 1, -1),
        np.linspace(0.01, 0.99, 99),
        1.0 - 10.0 ** -np.arange(2, 16),
    ]
)


#: By how much a survival function falls within a rounding of a time that
#: many end at together, at least (see ``ending_together``): one that falls
#: over as little as a hundredth of the time falls by less.
_TOGETHER = 1e-12

#: Each model's ``knots``, kept while the model lives: a search over ages
#: asks for them at every age, and a Bayesian fit's take a second or more.
_KNOTS: "weakref.WeakKeyDictionary[Any, np.ndarray]" = (
    weakref.WeakKeyDictionary()
)


def knots(model) -> np.ndarray:
    """Quantiles of ``model`` to split the grid's cells at (``_quantiles``):
    an array to be read, not written to."""
    try:
        return _KNOTS[model]
    except (KeyError, TypeError):  # not kept yet, or not a model
        pass
    found = _quantiles(model)
    found.flags.writeable = False
    try:
        _KNOTS[model] = found
    except TypeError:  # not weakly referenced
        pass
    return found


def ending_together(sf: Callable, splits) -> np.ndarray:
    """Those of ``splits``, quantiles of the time that ``sf`` is the survival
    function of, at which many units' times end at once: it is always as long
    (a fixed time), or is with a chance of its own. At any other it only
    falls fast, as just after 0, and a value there is not one to be read just
    after it (see ``curve_jumps``)."""
    splits = np.asarray(splits, dtype=float)
    before, after = just_before(splits), just_after(splits)
    falls = np.asarray(sf(before)) - np.asarray(sf(after))
    return splits[falls > _TOGETHER]


def _quantiles(model) -> np.ndarray:
    """The quantiles at ``_KNOT_PROBABILITIES``, those that are finite, of
    those of ``model``'s times that are neither 0 (a unit dead on arrival)
    nor without end (one that never fails): from its quantile function or,
    where it has none that takes these (a mixture of fixed times), its
    survival function."""
    probabilities = _KNOT_PROBABILITIES
    try:
        with np.errstate(all="ignore"):
            dead = 1.0 - float(np.ravel(model.sf(np.zeros(1)))[0])
    except MODEL_ERRORS:
        dead = 0.0
    ending = 1.0 - never_fails(model)
    if dead > 0.0 or ending < 1.0:
        probabilities = dead + (ending - dead) * probabilities
    for quantiles in (
        lambda p: np.asarray(model.qf(p), dtype=float).ravel(),
        lambda p: _inverted(model.sf, 1.0 - p),
    ):
        try:
            with np.errstate(all="ignore"):
                q = quantiles(probabilities)
        except MODEL_ERRORS:
            continue
        return q[np.isfinite(q)]
    return np.empty(0)


def _inverted(sf: Callable, left: np.ndarray) -> np.ndarray:
    """The first time by which a survival function ``sf`` is down to each of
    ``left`` (inf if it never is): by bisection on the numbers' bits, which
    are in their order from 0 up, so that it ends on neighbouring numbers
    and finds a jump where it is."""
    before = np.zeros(len(left), dtype=np.int64)
    by = np.full(len(left), np.inf).view(np.int64)
    while np.any(by - before > 1):
        middle = before + (by - before) // 2
        over = np.asarray(sf(middle.view(float)), dtype=float) <= left
        before, by = np.where(over, before, middle), np.where(over, middle, by)
    at_once = np.asarray(sf(np.zeros(1)), dtype=float) <= left
    return np.where(at_once, 0.0, by.view(float))


def tabulated(
    s: np.ndarray, left: np.ndarray
) -> Tuple["Survival", np.ndarray]:
    """A time that is over by the last of ``s``, times in order from 0, of
    which ``left`` is the chance that it is not at each: its survival
    function and its CDF, a monotone cubic between them each (a survival
    function still), and its quantiles."""
    from scipy.interpolate import PchipInterpolator

    def read(values: np.ndarray, past: float) -> Callable:
        table = PchipInterpolator(s, values, extrapolate=False)

        def at(x):
            x = np.asarray(x, dtype=float)
            inside = np.clip(x, 0.0, s[-1])
            return np.where(x > s[-1], past, np.clip(table(inside), 0.0, 1.0))

        return at

    # (But for the rounding of what it was worked out from.)
    left = np.minimum.accumulate(np.clip(left, 0.0, 1.0))
    wanted = 1.0 - _KNOT_PROBABILITIES
    falls = np.interp(wanted, left[::-1], s[::-1])
    law = Survival(read(left, 0.0), read(1.0 - left, 1.0))
    return law, np.unique(falls[falls > 0.0])


class RepairScale(NamedTuple):
    """A repair time's scales (see ``repair_scale``): ``width``, over
    which its density is spread (inf if unknown); ``fixed``, the time
    itself if it is a fixed one (else None); its quantiles ``times``
    with the probability ``left`` of lasting longer than each; and the
    ``least`` that one that varies can be, if many are over soon after that
    (else None)."""

    width: float
    fixed: Optional[float]
    times: np.ndarray
    left: np.ndarray
    least: Optional[float] = None

    @property
    def ends(self) -> Optional[float]:
        """When many can first be over, if none is before: a fixed time as it
        is, or the least that it can be."""
        return self.least if self.fixed is None else self.fixed

    def reach(self, share: float) -> float:
        """The time by which all but ``share`` of the repairs are over
        (the last quantile known, for a smaller share)."""
        if self.fixed is not None:
            return self.fixed
        if not self.times.size:
            return 0.0
        late = self.times[self.left <= share]
        return float(late[0] if late.size else self.times[-1])

    def again(self, dead: float) -> float:
        """The time by which next to none is still down of units that are
        repaired, and then with a chance of ``dead`` at once again, however
        often."""
        if not self.times.size or not 0.0 < dead < 1.0:
            return 0.0
        most = np.log(_NEXT_TO_NONE) / np.log(dead)
        return float(self.times[-1]) + most * self.reach(0.25)


def repair_scale(sf: Callable, splits) -> RepairScale:
    """The scales of a repair time with survival function ``sf`` (and
    quantiles ``splits``), of the repairs that take any time if some take
    none: its width, the middle half of its distribution, or its lower
    quartile if that is less (most of the density near 0, with a long
    tail) or if that half is at one time (part of a mixture); a fixed time
    itself. A repair in no time, or one that never ends, has a width of
    inf."""
    q = np.unique(np.asarray(splits, dtype=float))
    q = q[np.isfinite(q) & (q > 0.0)]
    left = np.asarray(sf(q), dtype=float) if q.size else np.empty(0)
    lasting = float(np.asarray(sf(np.zeros(1)))[0])
    lower, upper = q[left <= 0.75 * lasting], q[left <= 0.25 * lasting]
    if not upper.size:
        return RepairScale(np.inf, None, q, left)
    width, quartile = float(upper[0] - lower[0]), float(lower[0])
    if width > 0.0:
        least = _suddenly_from(sf, q)
        return RepairScale(min(width, quartile), None, q, left, least)
    before = float(np.asarray(sf(np.array([quartile * (1.0 - 1e-12)])))[0])
    if before < lasting:
        return RepairScale(quartile, None, q, left)
    return RepairScale(np.inf, quartile, q, left)


def _suddenly_from(sf: Callable, splits: np.ndarray) -> Optional[float]:
    """The least that a time can be (survival function ``sf``, quantiles
    ``splits``), if more are over soon after it than go as the square of the
    time since: what follows then turns there. Else None."""
    least = _time_range(sf, splits)[0]
    soon = _EARLIEST * (float(np.median(splits)) - least)
    if not (least > 0.0 and soon > 0.0):
        return None
    over = float(_ended(sf)(np.array([least + soon]))[0])
    return least if over > _EARLIEST**2 else None


def _fine(repair: RepairScale, cdfs, step: float) -> float:
    """The share of the repairs that could be under way for which a grid
    of ``step`` is fine enough: 1 or more, for all of them.

    A unit that fails within a step of its start (with the probability the
    ``cdfs`` of its life give there: the first unit's and a new one's) is
    back at the repair's rate, about one over its width: the curve bends
    by that probability over the step and the width, and is an eighth of
    that times the step squared off a line across the step. That is to be
    within ``_EARLY_ERROR``: the grid's own error, of the units it puts
    into service being spread over the steps, is then no more. And between
    its points the curve is read as a parabola (``_read``), which follows
    a repair ``_REPAIR_STEPS`` steps wide to about 1e-8 of the probability
    itself, however small, and one of fewer to as much more as their
    share squared is less. As the repairs that could be under way end, the
    curve straightens: a grid too coarse by a share is fine once all but
    that share of them are over. (A fixed repair time is to be
    ``_FIXED_STEPS`` steps or more.) A unit that cannot fail within a step
    has no repair to resolve there (nor has one that fails in it with a
    probability below the least normal number, which has no digits to
    keep)."""
    if repair.fixed is not None:
        return repair.fixed / (_FIXED_STEPS * step)
    at = np.array([step])
    failing = max(float(np.asarray(cdf(at))[0]) for cdf in cdfs)
    if not np.isfinite(repair.width) or not failing >= _LEAST:
        return np.inf
    # (In turn: over no time at all, the product of two is below any float.)
    spread = 8.0 * _EARLY_ERROR * repair.width / step / failing
    steps = repair.width / step / _REPAIR_STEPS
    return min(spread, steps * steps)


def soon_step(
    cdf: Callable, repair: RepairScale, step: float, end: float
) -> float:
    """The step for units of a life with ``cdf`` replaced at an age, at most
    ``step``, followed to ``end``.

    One that fails soon after it is put in, more than once, comes to its age
    just after the units on schedule do. The early grids follow it from 0,
    but no finer grid does from each age on: there the grid puts the units
    that failed twice within a step at its points, and so some of them, their
    failures, repairs and replacements, before the age. So few are to fail
    twice within a step; and, where a repair is over within a few, few once.
    (Of the live ones: those dead on arrival are followed by themselves, see
    ``_dead_on_arrival``.)"""
    dead = float(np.asarray(cdf(np.zeros(1)))[0])
    finest = max(step / _SOON_MOST, end / _SOON_POINTS)
    while step > finest:
        soon = float(np.asarray(cdf(np.array([step])))[0]) - dead
        width = repair.width if repair.fixed is None else repair.fixed
        short = 0.0 < width < _SOON_REPAIR * step
        if not soon > (_SOON if short else _SOON_TWICE) * (1.0 - dead):
            break
        step = 0.5 * step
    return step


def _bend(cdf: Optional[Callable], step: float) -> float:
    """How far ``cdf`` is from linear across each of the first cells of a
    grid of ``step``, at most: at their middles (0 for no ``cdf``). A life
    whose density is unbounded at 0, or rises from 0 there, bends within
    the first steps of any grid sized by its scale."""
    if cdf is None:
        return 0.0
    edges = step * np.arange(_BEND_CELLS + 1)
    at = np.asarray(cdf(edges), dtype=float)
    middle = np.asarray(cdf(edges[:-1] + 0.5 * step), dtype=float)
    return float(np.max(np.abs(middle - 0.5 * (at[:-1] + at[1:]))))


def _bend_again(
    first: "First", cdf: Callable, repair_sf: Callable, step: float
) -> float:
    """``_bend`` of the units put in at once as the first fails, whose life
    has the ``cdf``: by the chance that it fails in as many cells and that a
    repair takes no time (those that take some are ``_fine``'s)."""
    if first.cdf is None:
        return 0.0
    reach = np.array([0.0, _BEND_CELLS * step])
    before, failed = np.asarray(first.cdf(reach), dtype=float)
    at_once = 1.0 - float(np.asarray(repair_sf(np.zeros(1)), dtype=float)[0])
    chance = float(failed - before) * at_once
    return chance * _bend(cdf, step) if chance > 0.0 else 0.0


def _failing_again(first: "First", cdf: Callable, step: float) -> float:
    """At most the chance that a unit down at 0 has failed again (its life's
    ``cdf``) in the steps of a grid of ``step`` that a finer one would take
    from it: that it is back by their end, and that a new unit fails in as
    long (0 for a unit up at 0).

    A grid puts a unit into service at its points, not between them, so how
    often it has failed since is off by the square of a step over the time
    since: by far too much in those first steps, unless that is next to
    nothing. (One dead on arrival fails as it is back: a grid has that right,
    if units are back at a rate. Finer than need be, how soon one is back
    would be lost in the rounding of how long it has been down.)"""
    if first.down_sf is None:
        return 0.0
    end = step * _EARLY_STEPS / _EARLY_RATIO
    back = _Time.of(_ended(first.down_sf), end)
    dead, failed = np.asarray(cdf(np.array([0.0, end])), dtype=float)
    return back.by_one * float(failed - (dead if back.power == 1.0 else 0.0))


def on_grid(step: float, time: float, other: Optional[float] = None) -> float:
    """The greatest step up to ``step`` of which ``time`` is a multiple
    (``step`` itself for a ``time`` shorter than it), and ``other`` too
    where the two are whole multiples of a time no shorter than half of
    ``step`` (else ``time`` alone)."""
    if other is not None and other > 0.0 and time > 0.0:
        less, more = sorted((time, other))
        ratio = Fraction(more / less).limit_denominator(_COMMON)
        common = less / ratio.denominator
        if (
            abs(ratio.numerator * common - more) <= 1e-12 * more
            and common >= 0.5 * step
        ):
            return common / max(np.ceil(common / step), 1.0)
    if not 0.0 < step <= time:
        return step
    return time / np.ceil(time / step)


def _points(step: float, size: int, splits) -> np.ndarray:
    """The first ``size`` points of a grid of ``step``, each that only
    rounding tells from one of a life's quantiles ``splits`` at the first of
    those: a last digit past the time it is guaranteed for, many units may
    have failed."""
    t = step * np.arange(size)
    splits = -np.sort(-np.asarray(splits, dtype=float))
    k = np.rint(splits / step)
    near = (k > 0.0) & (k < size)
    k, splits = k[near].astype(int), splits[near]
    same = np.abs(t[k] - splits) <= 4.0 * np.spacing(splits)
    t[k[same]] = splits[same]
    return t


def _cell_integrals(f: Callable, t: np.ndarray, splits) -> np.ndarray:
    """The integral of ``f`` over each cell ``(t[k-1], t[k]]``: 4-point
    Gauss-Legendre on the cells split at ``splits``."""
    return _sf_moments(f, t, t[:-1], 1.0, splits, powers=1)[0]


def _integral_to(sf: Callable, splits, y: np.ndarray) -> np.ndarray:
    """The integral of ``sf`` from 0 to each ``y`` (0 for one up to 0): a
    dip's, whose value is exact at any time, by the Gauss-Kronrod rule on
    pieces between ``splits`` and the times asked for, halved until the
    integral is accurate to ``_mean_lifetime.RTOL``
    (``_mean_lifetime._integrals``), and added up."""
    from repyability.rbd._mean_lifetime import _integrals

    y = np.maximum(np.asarray(y, dtype=float), 0.0)
    splits = np.asarray(splits, dtype=float)
    inside = splits[(splits > 0.0) & (splits < y.max(initial=0.0))]
    edges = np.unique(np.concatenate([[0.0], y, inside]))
    if len(edges) < 2:
        return np.zeros(len(y))
    pieces = _integrals(sf, edges, what="the downtime")
    return np.append(0.0, np.cumsum(pieces))[np.searchsorted(edges, y)]


def _sf_moments(
    sf: Callable,
    edges: np.ndarray,
    origins: np.ndarray,
    h: float,
    splits,
    powers: int = 3,
) -> np.ndarray:
    """The integrals of ``sf(u) zeta^p`` over each cell ``(edges[m],
    edges[m + 1]]``, ``p = 0 .. powers - 1`` (one row each), ``zeta = (u -
    origins[m]) / h``: the grid's cell quadrature, 4-point
    Gauss-Legendre on the cells split at ``splits``. ``edges`` rise
    strictly."""
    splits = np.asarray(splits, dtype=float)
    inside = splits[(splits > edges[0]) & (splits < edges[-1])]
    parts = np.union1d(edges, inside) if inside.size else edges
    a, b = parts[:-1], parts[1:]
    middle, half = 0.5 * (a + b), 0.5 * (b - a)
    x = middle[:, None] + half[:, None] * _GL_X
    values = sf(x.ravel()).reshape(x.shape)
    cell = np.searchsorted(edges, a, side="right") - 1
    if powers > 1:
        zeta = (x - origins[cell][:, None]) / h
    rows = []
    for p in range(powers):
        weighted = values if p == 0 else values * zeta**p
        pieces = (weighted @ _GL_W) * half
        if parts is not edges:
            pieces = np.bincount(
                cell, weights=pieces, minlength=len(edges) - 1
            )
        rows.append(pieces)
    return np.array(rows)


class Survival:
    """The survival function ``sf`` of a time, with its CDF ``ended`` worked
    out as itself: a small chance that it is over so soon keeps its digits,
    which one less the other loses (see ``_ended``). And its ``density``,
    where that is known better than by their differences (see ``_density``;
    None: it is not)."""

    def __init__(
        self, sf: Callable, ended: Callable, density: Optional[Callable] = None
    ):
        self.sf, self.ended, self.density = sf, ended, density

    def __call__(self, x) -> np.ndarray:
        return self.sf(x)


class _OnGrids:
    """A function of time that a curve asks again and again for its values at
    a grid's points and its integrals over the cells: how likely a model's
    time is to be over by then, or not (``of(model, x)``). It keeps those it
    has worked out (of the integrals ``powers``, see ``_sf_moments``), by the
    grid's step, and works out only those further on that a longer grid
    has. A survival function's CDF is what ``over`` says, if it is given."""

    def __init__(
        self,
        of: Callable,
        model,
        powers: int = 1,
        over: Optional[Callable] = None,
    ):
        self.of, self.model, self.powers = of, model, powers
        self.over = over
        self._points: Dict[float, np.ndarray] = {}
        self._cells: Dict[float, np.ndarray] = {}

    def __call__(self, x) -> np.ndarray:
        return self.of(self.model, x)

    def at(self, t: np.ndarray) -> np.ndarray:
        """Its values at the points ``t`` of a grid from 0."""
        step = float(t[1] - t[0])
        known = self._points.get(step, np.empty(0))
        if len(known) < len(t):
            known = np.append(known, self(t[len(known) :]))  # noqa: E203
            self._points[step] = known
        return known[: len(t)]

    def moments(self, t: np.ndarray, splits) -> np.ndarray:
        """``_sf_moments`` over the grid's cells, each from its start."""
        step = float(t[1] - t[0])
        known = self._cells.get(step, np.empty((self.powers, 0)))
        have = known.shape[1]
        if have < len(t) - 1:
            on = t[have:]
            more = _sf_moments(self, on, on[:-1], step, splits, self.powers)
            self._cells[step] = known = np.append(known, more, axis=1)
        return known[:, : len(t) - 1]

    @cached_property
    def ended(self) -> "_OnGrids":
        """Of a survival function, the CDF (as ``Survival`` has it)."""
        over = self.over or (lambda model, x: 1.0 - self.of(model, x))
        return _OnGrids(over, self.model)


#: The times of models whose integrals are kept from one curve to the next,
#: within ``keeping_times``; and how many, the last used.
_TIMES: ContextVar[Optional[OrderedDict]] = ContextVar("times", default=None)
_MOST_TIMES = 8


@contextmanager
def keeping_times():
    """Within it, curves of the same models (the very objects) share their
    integrals (``on_grids``): a lever moved of a unit's life leaves its
    repair as it was."""
    token = _TIMES.set(OrderedDict())
    try:
        yield
    finally:
        _TIMES.reset(token)


def on_grids(
    of: Callable, model, powers: int = 1, over: Optional[Callable] = None
) -> _OnGrids:
    """``of(model, x)`` as a function of ``x`` that keeps its integrals over
    grids' cells (see ``_OnGrids``)."""
    times = _TIMES.get()
    if times is None:
        return _OnGrids(of, model, powers, over)
    key = of, id(model)
    if key not in times:
        times[key] = _OnGrids(of, model, powers, over)
    times.move_to_end(key)
    while len(times) > _MOST_TIMES:
        times.popitem(last=False)
    return times[key]


def _grid_moments(f: Callable, t: np.ndarray, splits, powers: int):
    """``_sf_moments`` of ``f`` over the cells of the grid ``t`` from 0, each
    from its own start: as kept, where ``f`` keeps them."""
    if isinstance(f, _OnGrids):
        return f.moments(t, splits)[:powers]
    return _sf_moments(f, t, t[:-1], t[1] - t[0], splits, powers)


def _lag_kernels(moments: np.ndarray) -> np.ndarray:
    """The integrals over each cell of time of a unit of down periods
    started on the grid (see ``GridCurve._cell_downtime``), from
    ``moments`` (see ``_sf_moments``) of the down time's survival function
    over the lag cells ``-1, 0, 1, ...`` (0 over cell -1: nothing is down
    before it starts), for periods started

    - spread over a grid point's hat (``V`` of the triangular density on
      ``[-h, h]``): down at lag ``y`` with probability ``E[sf(y - V)]``,
      whose integral up to ``y`` is ``integral of sf(u) Phi(y - u) du``,
      ``Phi`` the hat's CDF;
    - at a linear density in a cell ``[0, h]`` (see ``_survival_weights``):
      its part for a constant density (``base``), and for ``1 + beta (2 s /
      h - 1)`` the part times ``beta`` (``slope``).

    A row for each of the three, over each cell of lags from ``i h`` to
    ``(i + 1) h`` for ``i = -1, 0, ...``: the moments of the cells the hat
    or the cell spans, weighted by the polynomial in ``zeta`` that its
    CDF's differences are there (nothing to sum, so each keeps its own
    rounding)."""
    zero = np.zeros(1)
    # Cell i - 1's moments, cell i's, and cell i + 1's.
    _, p1, p2 = (np.concatenate([zero, v[:-2]]) for v in moments)
    c0, c1, c2 = (v[:-1] for v in moments)
    n0, n1, n2 = (v[1:] for v in moments)
    return np.array(
        [
            0.5 * p2
            + 0.5 * (c0 + 2.0 * c1 - 2.0 * c2)
            + 0.5 * (n0 - 2.0 * n1 + n2),
            p1 + (c0 - c1),
            (p1 - p2) + (c2 - c1),
        ]
    )


class _Term(NamedTuple):
    """A part of a unit's probability of being down on its grid: down
    periods with survival function ``sf`` (quantiles ``splits``) that
    start at the masses ``weights`` on the grid's points, each spread over
    its hat (``slopes`` None); or at a linear density in each cell, of
    mass ``weights`` and ``1 + beta (2 s / h - 1)`` in shape, ``slopes``
    being ``beta`` times the mass, for starts whose ``cdf`` is known (the
    first unit's failures, of quantiles ``cdf_splits``, and of a density
    ``pdf``, if that is)."""

    weights: np.ndarray
    slopes: Optional[np.ndarray]
    sf: Callable
    splits: Any
    cdf: Optional[Callable] = None
    cdf_splits: Any = ()
    pdf: Optional[Callable] = None


def _cells(cdf: Callable, t: np.ndarray, splits):
    """A (sub-)distribution with cumulative distribution function ``cdf``
    on the grid: its atom at 0, each cell's mass, and where in the cell
    (from 0 to 1) the cell's mean falls."""
    splits = np.asarray(splits, dtype=float)
    F = cdf.at(t) if isinstance(cdf, _OnGrids) else cdf(t)
    first = int(np.argmax(F > F[0]))
    if first:
        # (Of a time that may be over almost as soon as it can be, the mean of
        # the first cell it can be over in is that of ever smaller parts.)
        start, end = t[first - 1], t[first]
        inside = splits[(splits > start) & (splits < end)]
        start = np.max(inside[cdf(inside) <= F[0]], initial=start)
        splits = np.append(splits, start + (end - start) * _FIRST_CELL)
    integral = _grid_moments(cdf, t, splits, 1)[0]
    mass = np.diff(F)
    # E[X - t[k-1]; X in (t[k-1], t[k]]], by parts: from the cell's start,
    # so that its rounding is of the step, not of the time.
    h = np.diff(t)
    into = h * F[1:] - integral
    position = np.full(mass.shape, 0.5)
    whole = h * mass
    has = whole > 0.0
    position[has] = into[has] / whole[has]
    return float(F[0]), mass, np.clip(position, 0.0, 1.0)


def _atoms(cdf: Callable, splits, top: float) -> list:
    """The times in ``(0, top]`` at which ``cdf`` jumps, and the jumps:
    ``(time, probability)`` for each. They are looked for at ``splits``,
    its quantiles, which may be some roundings off the times they stand
    for."""
    s = np.unique(np.asarray(splits, dtype=float))
    s = s[(s > 0.0) & (s <= top)]
    if not s.size:
        return []

    def rise(share: float) -> np.ndarray:
        return cdf(s + share * s) - cdf(s - share * s)

    wide, jump = rise(1e-12), rise(1e-13)
    found = {}
    for near in s[(jump > 1e-12) & (wide - jump <= 1e-3 * jump)]:
        ends = near * np.array([1.0 - 1e-13, 1.0 + 1e-13])
        half = 0.5 * float(np.sum(cdf(ends)))
        before = last_within(
            lambda x: float(cdf(np.array([x]))[0]) < half, *ends.tolist()
        )
        beside = np.array([before, np.nextafter(before, np.inf)])
        found[float(beside[1])] = float(np.diff(cdf(beside))[0])
    return [(at, size) for at, size in found.items() if at <= top]


def _without(cdf: Callable, jumps: list) -> Callable:
    """``cdf`` less its ``jumps``, ``(time, probability)`` for each."""

    def spread(x):
        out = cdf(x)
        for at, jump in jumps:
            out = out - jump * (x >= at)
        return out

    return spread


def _from(sf: Callable, least: float) -> Survival:
    """The survival function ``sf`` of a time, past the ``least`` it can
    be."""
    ended, density = _ended(sf), getattr(sf, "density", None)
    return Survival(
        lambda s: np.asarray(sf(least + s), dtype=float),
        lambda s: np.asarray(ended(least + s), dtype=float),
        None if density is None else lambda s: density(least + s),
    )


def _ended(sf: Callable) -> Callable:
    """The CDF of a time with survival function ``sf``: its own, where that is
    known (``Survival``, ``_OnGrids``)."""
    own = getattr(sf, "ended", None)
    return own if own is not None else (lambda s: 1.0 - sf(s))


def _exact_times(cdf: Callable, splits, top: float) -> list:
    """The times up to ``top`` at which what has the CDF ``cdf`` ends with a
    probability of its own, 0 first: ``(time, probability)`` for each."""
    return [(0.0, float(cdf(np.zeros(1))[0]))] + _atoms(cdf, splits, top)


def _exact_starts(
    first: list, following: Callable, end: float
) -> Tuple[np.ndarray, np.ndarray]:
    """The exact times up to ``end`` at which a unit is put into service,
    in order, and the expected number put in at each: ``first``, a list of
    ``(time, probability)``, and after one put in at ``s`` those of
    ``following(s)``, by the time from ``s``. (A chance under 1e-15 is let
    go.)"""
    waiting = list(first)
    heapq.heapify(waiting)
    times, chances = [], []
    while waiting:
        time, chance = heapq.heappop(waiting)
        while waiting and waiting[0][0] <= time * (1.0 + 1e-12):
            chance += heapq.heappop(waiting)[1]
        after = following(time)
        # One that fails and is replaced at once is another then.
        chance /= 1.0 - sum(q for delay, q in after if delay == 0.0)
        times.append(time)
        chances.append(chance)
        for delay, q in after:
            if delay > 0.0 and time + delay <= end and chance * q > 1e-15:
                heapq.heappush(waiting, (time + delay, chance * q))
    return np.array(times, dtype=float), np.array(chances, dtype=float)


def _spread_density(
    cdf: Callable, pdf: Optional[Callable], splits, top: float
) -> Callable:
    """How fast what has the CDF ``cdf`` ends at each time, but for the
    share that ends at exact times (up to ``top``), which has no rate: its
    density ``pdf`` where it has no such share, else the slope of the rest
    of ``cdf``."""
    jumps = _atoms(cdf, splits, top)
    if pdf is not None and not jumps:
        return pdf
    spread = _without(cdf, jumps)

    def density(x):
        for at, _ in jumps:
            # At an exact end, just after it, however either is rounded.
            near = np.abs(x - at) <= 1e-12 * at
            x = np.where(near, at * (1.0 + 1e-12), x)
        return _density(Survival(lambda s: 1.0 - spread(s), spread), x, splits)

    return density


def _lattice(atom: float, mass: np.ndarray, position: np.ndarray):
    """The measure on the grid points that keeps each cell's mass and mean:
    the atom at 0, and each cell's mass split between its ends."""
    upper = mass * position
    c = np.zeros(len(mass) + 1)
    c[0] = atom
    c[:-1] += mass - upper
    c[1:] += upper
    return c


def _atom_lattice(mass: float, at: float, t: np.ndarray) -> np.ndarray:
    """An atom of ``mass`` at time ``at`` as a measure on the grid (split
    between the grid points either side, keeping its mean)."""
    c = np.zeros(len(t))
    h = t[1] - t[0]
    if mass <= 0.0 or at > t[-1]:
        return c
    k = int(np.floor(at / h))
    if k >= len(t) - 1:
        c[-1] = mass
        return c
    upper = at / h - k
    c[k] += mass * (1.0 - upper)
    c[k + 1] += mass * upper
    return c


def _survival_weights(sf: Callable, t: np.ndarray, splits):
    """The weights by which down periods starting in a cell, or spread over
    a hat function about a grid point, are still under way ``i`` steps
    later (``sf`` is the down time's survival function).

    ``flat[i]`` and ``slope[i]`` integrate ``sf`` over lags ``[i h, (i + 1)
    h)`` against a constant and a linear density in the starting cell;
    ``hat[i]`` against a hat of half-width ``h`` about lag ``i h`` (none of
    it at negative lags, before the start).
    """
    h = t[1] - t[0]
    # Its integrals over each cell, and weighted by the position in it.
    whole, rising = _grid_moments(sf, t, splits, 2)
    flat = whole / h
    slope = (0.5 * whole - rising) / h
    hat = np.zeros(len(t))
    hat[0] = (whole[0] - rising[0]) / h
    hat[1:-1] = (rising[:-1] + whole[1:] - rising[1:]) / h
    hat[-1] = rising[-1] / h
    return flat, slope, hat


def _series_inverse(p: np.ndarray, n: int) -> np.ndarray:
    """The first ``n`` coefficients of the power series ``1 / p``: Newton's
    iteration, with FFT products."""
    q = np.array([1.0 / p[0]])
    m = 1
    while m < n:
        m = min(2 * m, n)
        e = -_convolve(p[:m], q, m)
        e[0] += 2.0
        q = _convolve(q, e, m)
    return q


#: The tilts ``t`` of ``_direct``'s FFTs: 0 and the powers of two while
#: ``exp(-t)`` is a normal float.
_TILTS = np.concatenate(
    [
        [0.0],
        2.0 ** np.arange(np.floor(np.log2(-np.log(np.finfo(float).tiny))) + 1),
    ]
)


def _fft_error(length: int) -> float:
    """Percival's bound on the error of a convolution by a complex radix-2
    FFT of ``length`` (a power of two), relative to the product of the
    series' 2-norms (Brent and Zimmermann, Modern Computer Arithmetic,
    Theorem 3.3.2): ``(1 + u)^(3n) (1 + u sqrt 5)^(3n + 1) (1 + b)^(3n) -
    1``, ``n = log2(length)``, ``u`` the unit roundoff and ``b`` the
    twiddle factors' error, taken as ``u``."""
    u = 0.5 * float(np.finfo(float).eps)
    n = math.log2(length)
    return math.expm1(
        3 * n * math.log1p(u)
        + (3 * n + 1) * math.log1p(u * math.sqrt(5.0))
        + 3 * n * math.log1p(u)
    )


def _direct(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The first ``n = len(a)`` terms of the convolution of ``a`` and
    ``b``, each to the rounding of its own terms (``k`` ulps of term
    ``k``, the bound on a direct sum's rounding), not of the largest. The
    terms before the series' first terms' sum are 0.

    By FFTs (complex, radix 2) of the series, each from its first term,
    tilted by ``exp(-t k / m)``, ``m`` the terms still wanted (the first
    ``m`` terms take the first ``m`` of each series): a product's error is
    within ``_fft_error`` of ``|a~| |b~|`` (the tilted series' 2-norms), so
    term ``k``'s, tilted back, within that times ``exp(t k / m)``. Each
    term is taken from the first tilt whose bound is within its own
    rounding, and the terms no tilt keeps to it are summed directly."""
    from scipy import fft

    from repyability.utils.vectors import dot

    out = np.zeros(len(a))
    start_a, start_b = _start(a), _start(b)
    first = start_a + start_b
    a, b = a[start_a:], b[start_b:]
    left = np.arange(len(out) - first)
    for t in _TILTS:
        if not left.size:
            break
        m = int(left[-1]) + 1
        length = 1 << (2 * m - 1).bit_length()
        weight = np.exp(-t * np.arange(m) / m)
        spectrum: Any = None
        bound: Any = _fft_error(length)
        back = 1.0 / weight[left]
        for series in (a, b):
            tilted = series[:m] * weight
            # Over its largest term: a square in the norm of a series
            # tilted this far may be too small for a float.
            largest = np.max(np.abs(tilted))
            tilted /= largest
            back *= largest
            bound *= np.linalg.norm(tilted)
            transform = fft.fft(tilted, length)
            if spectrum is None:
                spectrum = transform
            else:
                spectrum *= transform
            del transform
        product = fft.ifft(spectrum, overwrite_x=True).real[left] * back
        own = _EPS * np.maximum(first + left, 1) * np.abs(product)
        kept = bound * back <= own
        out[first + left[kept]] = product[kept]
        left = left[~kept]
    for j in left:
        out[first + j] = dot(a[: j + 1], b[j::-1])
    return out


_EPS = float(np.finfo(float).eps)


def _convolve(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """The first ``n`` terms of the convolution of ``a`` and ``b``, by
    FFT."""
    from scipy import fft

    length = fft.next_fast_len(len(a) + len(b) - 1, real=True)
    return fft.irfft(fft.rfft(a, length) * fft.rfft(b, length), length)[:n]


class _Spectra:
    """Convolutions of series of at most ``size`` terms, by FFT at one
    length, each series transformed once however many convolutions it is
    in (a series is not changed once it has been in one). A transform is kept
    while its series is: of a grid of millions of points, those of what is only
    on the way to something else would be most of its memory."""

    def __init__(self, size: int):
        from scipy import fft

        self._fft = fft
        self.size = size
        self.length = fft.next_fast_len(2 * size - 1, real=True)
        self._known: Dict[int, Tuple[weakref.ref, np.ndarray]] = {}

    def _of(self, x: np.ndarray) -> np.ndarray:
        known = self._known.get(id(x))
        if known is not None and known[0]() is x:
            return known[1]
        transform = self._fft.rfft(x, self.length)
        gone = partial(self._forget, id(x))
        self._known[id(x)] = (weakref.ref(x, gone), transform)
        return transform

    def clear(self) -> None:
        """Drop every transform."""
        self._known.clear()

    def _forget(self, key: int, of: weakref.ref) -> None:
        """Drop the transform of a series that is gone (another may have come
        to its place since)."""
        if key in self._known and self._known[key][0] is of:
            del self._known[key]

    def convolve(
        self, a: np.ndarray, b: np.ndarray, n: Optional[int] = None
    ) -> np.ndarray:
        """The first ``n`` (by default ``size``) terms of the convolution
        of ``a`` and ``b``: of series that start at their terms ``p`` and
        ``q``, it starts at ``p + q``, zeros before (not the FFT's
        rounding)."""
        product = self._of(a) * self._of(b)
        out = self._fft.irfft(product, self.length)[
            : self.size if n is None else n
        ]
        out[: _start(a) + _start(b)] = 0.0
        return out


def _power(series: np.ndarray, n: int, convolve: Callable) -> np.ndarray:
    """``series`` convolved ``n`` times, by ``convolve``, with ``delta_0``."""
    out = np.zeros(len(series))
    out[0] = 1.0
    while n > 0:
        if n % 2:
            out = convolve(out, series)
        series, n = convolve(series, series), n // 2
    return out


def _start(x: np.ndarray) -> int:
    """The index of the first term of ``x`` that is not 0 (its length if
    none is)."""
    nonzero = np.flatnonzero(x)
    return int(nonzero[0]) if nonzero.size else len(x)


def _running(lattice: np.ndarray) -> np.ndarray:
    """The expected number of a lattice's events before each grid point:
    each point's mass is spread over its hat function (see ``_lattice``),
    so half of a point's own mass falls before it, and the mass at 0 falls
    wholly before the next point (none before 0)."""
    out = np.zeros(len(lattice))
    out[1:] = np.cumsum(lattice)[:-1] + 0.5 * lattice[1:]
    return out


def _bends(counts: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """How the ``counts`` of a ``lattice``'s events before each grid point
    bend across each cell (see ``_read``). A point's mass is spread over
    its hat, so it is the rate, over a step, at which the count rises
    there: of the parabolas through the cell's ends, the one with the rate
    of its end, or the nearest to it that never falls."""
    return np.append(_curved(np.diff(counts), lattice[1:]), 0.0)


def _curved(rise: np.ndarray, at_end: np.ndarray) -> np.ndarray:
    """That of a cell across which they ``rise`` so, with so many at its
    end."""
    return np.clip(rise - at_end, -rise, rise)


def _read(
    times: np.ndarray,
    values: np.ndarray,
    bends: np.ndarray,
    x: np.ndarray,
    ends: Optional[np.ndarray] = None,
) -> np.ndarray:
    """The grid's ``values`` (at its points ``times``) at each time ``x``:
    between two points the parabola ``v + s (w - v) + s (1 - s) c``, ``v``
    and ``w`` the values at them, ``s`` how far from one to the other ``x``
    is (0 to 1) and ``c`` the cell's bend (``bends``, at its first point;
    0 at the last); past the grid's end, its last value. ``ends``, if
    given, are each cell's own ``w``.

    ``c`` gives the parabola the cell's own integral, that of the sums the
    values at the points are, taken between them as at them. A line leaves
    out how the values bend within the cell, the square of the step; the
    parabola is off by its cube.

    In a cell where a probability is high at an end for far less than a step
    (at a replacement age, as what is down there is repaired within the
    hour), the parabola of its integral falls towards 0 or below. There the
    value falls from the end as a square, over the width that gives the
    cell its integral, to the lower of the ends (to 0, where the cell's
    mean is lower still)."""
    last = len(times) - 1
    k = np.clip(np.searchsorted(times, x, side="right") - 1, 0, last)
    s = np.clip((x - times[k]) / times[1], 0.0, 1.0)
    end = values[np.minimum(k + 1, last)] if ends is None else ends[k]
    start, bend = values[k], bends[k]
    out = start + s * (end - start + (1.0 - s) * bend)
    brief = (start + end > 0.0) & (start + end + bend < 0.0)
    if brief.any():
        s, start, end = s[brief], start[brief], end[brief]
        mean = 0.5 * (start + end) + bend[brief] / 6.0
        low = np.minimum(start, end)
        low = np.where(mean > low, low, 0.0)
        above = start + end - 2.0 * low
        width = np.maximum(3.0 * (mean - low) / above, _LEAST)
        out[brief] = (
            low
            + (start - low) * np.maximum(1.0 - s / width, 0.0) ** 2
            + (end - low) * np.maximum(1.0 - (1.0 - s) / width, 0.0) ** 2
        )
    return out


def multiples_before(x: np.ndarray, interval: float) -> np.ndarray:
    """How many of ``interval, 2 interval, ...`` (each ``k * interval``, as
    the simulation schedules them) fall strictly before each ``x``."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        k = np.maximum(np.ceil(x / interval) - 1.0, 0.0)
    # Rounding in the division: one more or one fewer.
    k = np.where((k + 1.0) * interval < x, k + 1.0, k)
    k = np.where((k >= 1.0) & (k * interval >= x), k - 1.0, k)
    return k


#: The kinds of a curve's expected events (see ``GridCurve.events``).
KINDS = ("failures", "planned", "corrective", "preventive", "inspections")


def _events(
    failures: np.ndarray,
    planned: Optional[np.ndarray] = None,
    corrective: Optional[np.ndarray] = None,
    preventive: Optional[np.ndarray] = None,
    inspections: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """A curve's expected events before each time (see
    ``GridCurve.events``), none of those not given."""
    zero = np.zeros_like(failures)
    each = (
        failures,
        zero if planned is None else planned,
        failures if corrective is None else corrective,
        zero if preventive is None else preventive,
        zero if inspections is None else inspections,
    )
    return dict(zip(KINDS, each))


class Atoms(NamedTuple):
    """A node's events at exact times (see ``GridCurve.atoms``): when, and
    at each the probability that it fails there, that it is taken down for
    planned maintenance there, and that it is maintained there (a
    preventive replacement, taking time or not); ``drop``, how much of
    its point availability there (``at``) those events take off (none for
    an outage in no time); and ``arriving``, the probability that a unit
    put into service there is dead on arrival, failing once it is in."""

    times: np.ndarray
    failure: np.ndarray
    planned: np.ndarray
    preventive: np.ndarray
    drop: np.ndarray
    arriving: np.ndarray

    @staticmethod
    def none() -> "Atoms":
        return Atoms(*(np.empty(0) for _ in Atoms._fields))


class Later(NamedTuple):
    """What has been worked out of the units put in after the first, each as
    the others: what follows from one (``_on_schedule.Own``; None, if those on
    schedule are not followed by themselves), and how long it is until one is
    live (``_dead_on_arrival.UntilLive``; None, if that is not followed by
    itself)."""

    unit: Any = None
    until_live: Any = None


class First(NamedTuple):
    """The unit at 0 when it is not new (see ``unit_curve``): up, with
    ``cdf`` the distribution of its failure time from 0 (what is left of
    its life; ``splits`` its quantiles) and its preventive maintenance due
    at ``due`` (0 if it is due now, None if it has none); or down (``cdf``
    None), with ``down_sf`` the survival function of what is left of its
    repair or maintenance (``down_splits`` its quantiles; ``maintenance``
    whether it is maintenance, planned work, rather than a repair).
    ``stages``, for a unit up that degrades through stages, gives the
    probability that it is in each of them at each time from 0; ``pdf`` is
    ``cdf``'s density, for the rate of its failures. ``later`` is what the
    curve of another such unit has worked out of those put in after it."""

    cdf: Optional[Callable] = None
    splits: Any = ()
    due: Optional[float] = None
    down_sf: Optional[Callable] = None
    down_splits: Any = ()
    stages: Optional[Callable] = None
    maintenance: bool = False
    pdf: Optional[Callable] = None
    later: Later = Later()

    def after(self, time: float) -> "First":
        """The unit ``time`` later, if up until then and nothing can have
        happened to it: it can neither fail nor be due sooner."""
        cdf, stages, pdf = self.cdf, self.stages, self.pdf
        assert cdf is not None
        splits = np.asarray(self.splits, dtype=float) - time
        return self._replace(
            cdf=lambda s: cdf(time + s),
            splits=splits[splits > 0.0],
            due=None if self.due is None else self.due - time,
            stages=None if stages is None else lambda s: stages(time + s),
            pdf=None if pdf is None else lambda s: pdf(time + s),
        )


def _capped(cdf: Callable, limit: float, at_limit: float) -> Callable:
    """A failure time's CDF ``cdf`` with no failure from ``limit`` on: the
    unit is maintained then instead."""

    def capped(x):
        return np.where(x < limit, cdf(np.minimum(x, limit)), at_limit)

    return capped


def _until(pdf: Callable, limit: float) -> Callable:
    """A failure time's density ``pdf``, of a unit that is maintained at the
    ``limit`` (see ``_capped``)."""
    return lambda x: np.where(x < limit, pdf(np.minimum(x, limit)), 0.0)


def _weighted(function: Callable, weight: float) -> Callable:
    """``function`` times ``weight`` (``function`` itself for 1)."""
    if weight == 1.0:
        return function
    return lambda x: weight * np.asarray(function(x), dtype=float)


def _rows_of(function: Callable, count: int) -> List[Callable]:
    """Each of the ``count`` rows of what ``function`` gives, as a function
    of its own."""
    return [
        lambda x, j=j: np.asarray(function(x), dtype=float)[j]
        for j in range(count)
    ]


def _hat_before(t: np.ndarray, at: float) -> np.ndarray:
    """The share of each grid point's mass that falls before ``at``,
    the point's mass spread over its hat (the point at 0 over the first
    cell alone, see ``_running``)."""
    h = t[1] - t[0]
    d = (at - t) / h
    share = np.where(
        d <= -1.0,
        0.0,
        np.where(
            d <= 0.0,
            0.5 * (1.0 + d) ** 2,
            np.where(d < 1.0, 1.0 - 0.5 * (1.0 - d) ** 2, 1.0),
        ),
    )
    share[0] = 1.0 - (1.0 - min(at / h, 1.0)) ** 2
    return share


def _time_range(sf: Optional[Callable], splits) -> Tuple[float, float]:
    """The least and the greatest a maintenance time with survival
    function ``sf`` (and quantiles ``splits``) can be: ``(0, 0)`` for
    none (no time), its own for a fixed time. The least of one that varies is
    the last time by which none is over."""
    splits = np.asarray(splits, dtype=float)
    splits = splits[np.isfinite(splits) & (splits >= 0.0)]
    if sf is None or not splits.size:
        return 0.0, 0.0
    ended, top = _ended(sf), float(splits.max())

    def none(x: float) -> bool:
        return float(ended(np.array([x]))[0]) <= 0.0

    over = splits[np.asarray(ended(splits), dtype=float) > 0.0]
    if not over.size:
        return top, top
    if not none(0.0):
        return 0.0, top
    last = last_within(none, 0.0, float(over.min()))
    if last <= _SLIGHT * np.median(over):
        # (It is next to nothing, if not a time counted from an age, which a
        # shorter one than this does not change.)
        return 0.0, top
    after = float(np.nextafter(last, np.inf))
    now, soon = ended(after * np.array([1.0, 1.0 + 1e-12]))
    # (That at which some are over at once is a time that they take.)
    return (after if soon - now <= 1e-3 * now else last), top


def _switched(
    t, at, later, cycle1, cycle, new_cycle, convolve, share=None
) -> Tuple[np.ndarray, np.ndarray]:
    """Split the renewals ``later`` (after the first unit, whose cycle
    is ``cycle1``) of a unit whose cycle is ``cycle`` into those started
    before ``at``, of the first life, and those from it, whose cycle is
    ``new_cycle`` (see ``unit_curve``'s ``switch``): those before are each
    grid point's share before ``at`` (see ``_hat_before``), and the rest solve
    ``N = R + N * new_cycle``, ``R`` the renewals the units started
    before ``at`` bring from it. With the same cycle, the two add up to
    ``later``, but for rounding. ``share`` gives each grid point's share
    before ``at`` where it is not its hat's: of renewals at the points
    themselves."""
    if share is None:
        share = _hat_before(t, at)
    old = share * later
    brought = cycle1 + convolve(old, cycle) - old
    brought[t <= at - (t[1] - t[0])] = 0.0
    one_minus = -new_cycle
    one_minus[0] += 1.0
    return old, convolve(brought, _series_inverse(one_minus, len(t)))


def _guaranteed(
    cdf: Optional[Callable],
    splits,
    times: np.ndarray,
    due: Optional[float] = None,
) -> float:
    """The last time by which a unit cannot have failed, by its failure
    time's ``cdf`` (quantiles ``splits``): its life's offset, looked for in
    the first cell of the grid ``times`` in which its failures, but for those
    at exact times, can start (0 for a unit that may have failed by then, one
    dead on arrival, say, or is not up at 0; and for one ``due`` to be
    replaced before it can fail: by then, but for the time's last digits)."""
    if cdf is None:
        return 0.0
    spread = _without(cdf, _atoms(cdf, splits, float(times[-1])))(times)
    failed = np.flatnonzero(spread > spread[0])
    if not failed.size:
        return 0.0
    start, end = times[failed[0] - 1 : failed[0] + 1].tolist()

    def unfailed(x: float) -> bool:
        assert cdf is not None
        return float(cdf(np.array([x]))[0]) == 0.0

    if not start > 0.0 or not unfailed(start) or unfailed(end):
        return 0.0
    begin = last_within(unfailed, start, end)
    if due is not None and due <= begin * (1.0 + 1e-12):
        return 0.0
    return begin


def unit_curve(
    up_cdf: Callable,
    up_splits,
    repair_sf: Callable,
    repair_splits,
    step: float,
    n: int,
    age: Optional[float] = None,
    maintenance_sf: Optional[Callable] = None,
    maintenance_splits=(),
    counts: bool = False,
    stages: Optional[Callable] = None,
    first: Optional[First] = None,
    switch: Optional[Tuple[float, Callable, Any, Callable]] = None,
    up_pdf: Optional[Callable] = None,
    alone: bool = False,
    as_given: bool = False,
    successors: bool = False,
    served: Optional[Callable] = None,
) -> "GridCurve":
    """The point availability of a unit new at 0 over ``[0, n step]``, on
    the grid ``k step`` (see the module's docstring).

    ``up_cdf`` is its lifetime's cumulative distribution function (its
    value at 0 the fraction dead on arrival; below 1 at infinity if some
    units never fail) and ``repair_sf`` the survival function of its repair
    time. Under age replacement at ``age`` a unit still up at that age is
    maintained instead, for a time with survival function
    ``maintenance_sf`` (none: no time). The ``*_splits`` are times at which
    those distributions change quickly (their quantiles): the integrals
    split the cells there. With ``counts``, the curve counts the unit's
    expected events too (see ``UnitEvents``), and knows the rate of its
    failures from ``up_pdf``, its lifetime's density. ``stages``, for a
    unit that degrades through stages, gives the probability that a unit
    is in each of them at each age (one row per stage): the curve then
    follows the unit's stage over time too (see ``StageCurves``).

    ``first`` starts the unit from a state other than new (see ``First``):
    only its first unit (or what is left of its down time) differs, and
    the renewals after it are those of a new unit, convolved with when they
    start.

    ``switch``, ``(at, cdf, splits, pdf)``, gives the units put into
    service from the time ``at`` on another life (its CDF ``cdf``,
    quantiles ``splits`` and density ``pdf``), those put in before it
    keeping theirs: an upgrade that keeps the unit in service (see
    ``_curves._upgraded_curve``). The
    renewal equation's kernel then depends on when each unit starts: the
    renewals up to ``at`` are the first life's alone, and those from it
    are the second life's equation's, driven by what the units started
    before ``at`` bring (see ``_switched``). A grid point's renewals are
    spread over its hat, the share of which before ``at`` is taken to
    have started before it. To the same life, it is the curve without the
    switch (but for rounding). (Under age replacement there is none: see
    ``_kept_in_service``.)

    Of units that may be dead on arrival, under age replacement or repaired
    in a fixed time, the live ones alone are followed, each put in once one is
    (see ``_dead_on_arrival``, which has how long that takes from the curve of
    the unit ``as_given``); but where repairs vary, the finest of the early
    grids below have them all as they are, up to when one is maintained or a
    live one put in since can first fail.

    The grid's step follows the unit's life, and a repair many times
    shorter bends the curve within the first steps: a unit that fails at
    once is back within a step. The curve from 0 is therefore worked out
    again on *early grids*, each a quarter of the step of the one before
    and ``_EARLY_STEPS`` steps long (or to where the one before is fine
    enough), down to a step a repair is followed at (``_fine``), and each
    is the curve up to its end
    (``GridCurve.early``): the same equations, on a step for each time
    scale. So is a life that bends within the first steps (a density
    unbounded at 0, as a Weibull's of shape below 1, or one that rises
    from 0): the early grids go on until the first unit's failure time
    is all but linear across the first cells (``_bend``). So is a unit down
    at 0, which the grid puts into service at its points: they go on until
    it can hardly have failed again by the end of the last
    (``_failing_again``), but for one followed by itself from when it is
    back (see ``_on_schedule``). A unit of a life
    with an offset does all this from its offset, not from 0
    (``_guaranteed``), and its early grids start there: nothing happens to
    it before, so it is then a unit of that age. A fixed
    repair time bends the curve at exactly that time
    (the first unit's repairs start to end), so the early grids have it
    on their points where it is longer than their step (but where a
    replacement age falls within them, which they keep on theirs, and it too
    if they can: ``on_grid``). For a
    unit that starts down, what is left of that time is followed as a repair
    is: the new unit starts at its end. The first cells of the last grid are
    put right by what is known of a unit there (``_first_cells``).

    ``alone``, the curve is of the first unit alone, to the end of its first
    repair or to when it reaches its age (see ``_on_schedule.own``). With
    ``successors``, it has what comes of the units put in before any time
    from then on (its ``leaving``, see ``_kept_in_service``).

    ``served``, of a unit new at 0 with no such age, gives what its tasks do
    to it from when it is put in to its first failure, which its life is then
    the time to (``_partial_maintenance.Served``, by its repair, the time
    until a live one is in, the ``step`` and the last time asked for).
    """
    from ._dead_on_arrival import live_alone

    unit = up_cdf, up_splits, repair_sf, repair_splits
    arguments = dict(
        age=age,
        maintenance_sf=maintenance_sf,
        maintenance_splits=maintenance_splits,
        counts=counts,
        stages=stages,
        first=first,
        switch=switch,
        up_pdf=up_pdf,
        alone=alone,
        successors=successors,
    )
    live, end = None, (n + 1) * step
    if served is not None:
        live = live_alone(*unit, up_pdf, stages, None, end, True)
        until = None if live is None else live[1]["until_live"]
        repair = unit[2:] if live is None else live[0][2:]
        phases = served(repair, until, step, end)
        arguments.update(served=phases, up_pdf=phases.failing)
        up_cdf, up_splits = phases.failed, phases.splits
        unit = up_cdf, up_splits, *repair
        if live is not None:
            live = unit, dict(until_live=until)
    elif switch is None and not (alone or as_given):
        ends = (
            None if stages is not None else _sure_end(up_cdf, up_splits, end)
        )
        if (
            first is not None
            and first.cdf is not None
            and first.due is not None
        ):
            # (Unless the first is to be replaced before that.)
            soon = _sure_end(first.cdf, first.splits, first.due)
            ends = None if soon is None else ends
        if ends is not None and (age is None or age >= ends):
            # It fails when it comes to that age, as one is replaced at it.
            return _failing_at_age(ends, *unit, step, n, **arguments)
        late = age is None or age > end
        late = late and _starts_late(up_cdf, up_splits, up_pdf, step, n)
        arguments["by_itself"] = late
        known = None if first is None else first.later.until_live
        live = live_alone(*unit, up_pdf, stages, age, end, late, known)
    # Whether its finest grids may follow the dead ones as they are: until one
    # is maintained, or a live one put in since can first fail, if repairs
    # vary.
    alike = live is None
    if live is not None:
        up_cdf = live[0][0]
        alike = served is None and live[1]["until_live"].fixed is None

    def followed(step: float, n: int, alike: bool) -> GridCurve:
        """The unit's curve on one grid (``alike``: as it is, whether or not
        some may be dead on arrival)."""
        if live is None:
            return _grid_curve(*unit, step, n, **arguments)
        given = dict(arguments)
        for theirs in ("by_itself", "plan"):
            given.pop(theirs, None)
        if alike:
            return _grid_curve(*unit, step, n, **given)
        given.update(counts=True, as_given=True)
        of_live = {**arguments, **live[1]}
        if served is None:
            of_live["given"] = cache(
                lambda: unit_curve(*unit, step, n, **given)
            )
        return _grid_curve(*live[0], step, n, **of_live)

    curve = followed(step, n, False)
    curve.until_live = live[1]["until_live"] if live is not None else None
    arguments["successors"] = False
    # The down times whose units are put into service soon after 0: its
    # repairs, and what is left of the one it starts in.
    downs = [repair_scale(repair_sf, repair_splits)]
    # Whether the grid is to follow what a unit down at 0 does once back.
    again = False
    # Where the early grids start: at 0, if one new then may be dead on
    # arrival (and in a repair, or replaced in no time: one that failed).
    begin, dead = 0.0, False
    if first is None:
        first = First(up_cdf, up_splits, age, stages=stages, pdf=up_pdf)
        dead = live is not None or served is not None
    elif first.down_sf is not None and (curve.plan is None or alike):
        downs.append(repair_scale(first.down_sf, first.down_splits))
        again = True
    if not dead:
        begin = _guaranteed(first.cdf, first.splits, curve.times, first.due)
    if switch is not None and switch[0] <= begin:
        begin = 0.0
    if begin > 0.0:
        arguments["first"] = first = first.after(begin)
        n = max(n - int(begin / step), 1)
        curve.start_at(begin)
        if switch is not None:
            switch = (switch[0] - begin, *switch[1:])
            arguments["switch"] = switch
    else:
        # What is followed by itself is so on them all.
        arguments["plan"] = curve.plan
    # Those dead on arrival, where the grid follows their repairs.
    at_once = 0.0 if live is not None else float(up_cdf(np.zeros(1))[0])
    limit = None if age is None else age - begin
    due = min(np.inf if at is None else at for at in (first.due, limit))
    until_due = due if alike else 0.0
    if live is not None and alike:
        sure = _guaranteed(up_cdf, up_splits, curve.times)
        until_due = min(due, sure or np.inf)
        if first.down_sf is not None:
            # (Of a down time that many last as long as any can, as one cut
            # short, a grid spreads the last of the dead over its cells.)
            _, most = _time_range(first.down_sf, first.down_splits)
            until_due = min(until_due, most)
        up_cdf = unit[0]
    cdfs = [cdf for cdf in (up_cdf, first.cdf) if cdf is not None]
    # When its down times can first be over: on their points.
    over = [down.fixed for down in downs if down.fixed is not None]
    over = over or [down.least for down in downs[::-1] if down.least]
    last, alike = curve, live is None
    for _ in range(_EARLY_GRIDS_DOWN if again else _EARLY_GRIDS):
        fine = [(down, _fine(down, cdfs, step)) for down in downs]
        coarse = [(down, share) for down, share in fine if share < 1.0]
        if (
            not coarse
            and _bend(first.cdf, step) <= _EARLY_BEND
            and _bend_again(first, up_cdf, repair_sf, step) <= _EARLY_BEND
            and not (
                again and _failing_again(first, up_cdf, step) > _EARLY_CHANCE
            )
        ):
            break
        finer = step / _EARLY_RATIO
        steps = _EARLY_STEPS
        for down, share in coarse:
            # To where this grid is fine enough for the repairs left (and for
            # the few of the units dead on arrival that are still down).
            until = down.reach(share)
            if down.width < _REPAIR_STEPS * step:
                until = max(until, down.again(at_once))
            reach = int(np.ceil(until / finer))
            steps = min(max(steps, reach), _EARLY_MOST)
        n = min(_EARLY_RATIO * n, steps)
        if switch is not None and n * finer < switch[0]:
            # Before the switch the unit is the first life's alone.
            arguments["switch"] = None
        if over and (limit is None or limit > n * finer):
            finer = on_grid(finer, *over)
        elif len(over) == 1 and limit is not None:
            # Both, if they can be, and as far.
            end, finer = n * finer, on_grid(finer, limit, *over)
            n = int(np.ceil(end / finer - 1e-9))
        step = finer
        alike = live is None or (n + 1) * step < until_due
        last.early = followed(step, n, alike)
        if last.failed_curve is not None:
            last.failed_curve.early = last.early.failed_curve
        last = last.early
    known = first.cdf is not None and arguments["switch"] is None
    if alike and known and _CELLS * step < until_due:
        own = None if arguments["first"] is None else first.cdf
        apart = last.plan is not None
        last.put_right(
            first_cells(own, unit[0], repair_sf, step, alone, apart)
        )
    return curve


def _sure_end(cdf: Callable, splits, end: float) -> Optional[float]:
    """The age at which many units of a life of the CDF ``cdf`` (quantiles
    ``splits``) fail at once, and the rest have failed: that of an exact life.
    None if there is none up to ``end``."""
    atoms = _atoms(cdf, splits, end)
    if not atoms or not atoms[-1][0] > 0.0:
        return None
    last = float(atoms[-1][0])
    return last if float(cdf(np.array([last]))[0]) >= 1.0 else None


def _starts_late(
    cdf: Callable, splits, pdf: Optional[Callable], step: float, n: int
) -> bool:
    """Whether units of a life of the CDF ``cdf`` (quantiles ``splits``,
    density ``pdf``) that are not dead on arrival are sure to last for some
    steps of the grid, and then may fail: the curve bends as those put in at 0
    first do, and as much later for each put in later, as it does at 0. Or to
    its end: a unit is then down only until a live one is in, which is worked
    out by itself."""
    dead, by_end = np.asarray(cdf(np.array([0.0, step * n])), dtype=float)
    if by_end <= dead:
        return True

    def failed(x: np.ndarray) -> np.ndarray:
        return cdf(x) - dead

    begin = _guaranteed(failed, splits, step * np.arange(n + 1))
    if not begin > 0.0:
        return False
    if dead > 0.0 and pdf is not None:
        # Unless it is that so few fail at first that they are lost in the
        # rounding of those dead on arrival.
        if float(pdf(np.array([0.5 * begin]))[0]) > 0.0:
            return False
    return _bend(lambda y: failed(begin + y), step) > _EARLY_CHANCE


def _failing_at_age(
    ends: float,
    up_cdf: Callable,
    up_splits,
    repair_sf: Callable,
    repair_splits,
    step: float,
    n: int,
    first: Optional["First"] = None,
    **arguments,
) -> "GridCurve":
    """``unit_curve`` of a unit whose life is over at the age ``ends`` at the
    latest, at which many fail at once (all, for an exact life): that of one
    replaced at that age, in the time that a repair takes. So those that fail
    one after another at times all but known are followed as those that are
    replaced so are. What it counts of them are failures."""

    def lasting(cdf: Callable, until: float) -> Callable:
        """``cdf`` but for those that fail at ``until``."""
        before = float(cdf(np.array([np.nextafter(until, 0.0)]))[0])
        return _capped(cdf, until, before)

    if first is not None and first.cdf is not None:
        due = _sure_end(first.cdf, first.splits, (n + 1) * step)
        if due is not None:
            first = first._replace(
                cdf=lasting(first.cdf, due), due=due, pdf=None
            )
    finer = on_grid(step, ends, repair_scale(repair_sf, repair_splits).fixed)
    steps = int(np.ceil(n * step / finer - 1e-9))
    arguments.update(
        age=ends,
        maintenance_sf=repair_sf,
        maintenance_splits=repair_splits,
        first=first,
        up_pdf=None,
    )
    curve = unit_curve(
        lasting(up_cdf, ends),
        up_splits,
        repair_sf,
        repair_splits,
        finer,
        steps,
        **arguments,
    )
    grid: Optional[GridCurve] = curve
    while grid is not None:
        grid.failed_curve = None
        if grid.unit_events is not None:
            grid.unit_events.all_failures = True
        grid = grid.early
    if first is not None and first.maintenance:
        # All but the maintenance it starts in.
        curve.failed_curve = curve.without_first_dip()
    return curve


def _grid_curve(
    up_cdf: Callable,
    up_splits,
    repair_sf: Callable,
    repair_splits,
    step: float,
    n: int,
    age: Optional[float] = None,
    maintenance_sf: Optional[Callable] = None,
    maintenance_splits=(),
    counts: bool = False,
    stages: Optional[Callable] = None,
    first: Optional[First] = None,
    switch: Optional[Tuple[float, Callable, Any, Callable]] = None,
    up_pdf: Optional[Callable] = None,
    alone: bool = False,
    until_live: Any = None,
    given: Any = None,
    plan: Optional[tuple] = None,
    by_itself: bool = False,
    successors: bool = False,
    served: Any = None,
) -> "GridCurve":
    """A unit's curve on one grid, ``k step`` for ``k`` up to ``n`` (see
    ``unit_curve``, which gives it its early grids).

    Of units that may be dead on arrival, but of which the live ones alone
    are followed (see ``_dead_on_arrival``), ``until_live`` is how long after
    one is put in a live one is, and ``given()`` the curve of the unit as it
    is, the dead ones among them.

    ``plan`` is what another grid of the unit's curve has of the units on
    schedule (``GridCurve.plan``), which this one is then to follow alike.
    ``by_itself``, one put in after 0 is followed so though it is never
    replaced (see ``_starts_late``). With ``served``, each is by what that has
    of it up to its first failure, its tasks among it (see ``unit_curve``)."""
    from ._moments import moments
    from ._on_schedule import on_schedule, parted, resolved

    if switch is not None and stages is not None:
        raise NotImplementedError(
            "the stages of a unit whose life changes are not followed"
        )
    # One step more than asked for, left out of the curve: a grid's last
    # point holds only the half of its mass that its last cell gives it
    # (the cell after it the rest), so the values there would be off.
    n += 1
    t = _points(step, n + 1, up_splits)
    size = n + 1
    spectra = _Spectra(size)
    convolve = spectra.convolve
    # Units still up at ``limit`` are maintained (none within the grid if
    # there is no age replacement, or it comes after the grid's end).
    limit = np.inf if age is None else float(age)
    if limit <= t[-1]:
        F_limit = float(up_cdf(np.array([limit]))[0])
        fail_cdf = _capped(up_cdf, limit, F_limit)
        fail_splits = np.append(np.asarray(up_splits, dtype=float), limit)
        preventive = 1.0 - F_limit
    else:
        fail_cdf, fail_splits, preventive = up_cdf, up_splits, 0.0

    repair = (repair_sf, repair_splits)
    atom, mass, position = _cells(fail_cdf, t, fail_splits)
    spread_fails = _lattice(0.0, mass, position)
    if served is not None:
        plan = served.plan
        phases = served.lattices(step, size)
        spread_fails = phases.fails
    fails = spread_fails.copy()
    fails[0] += atom
    repair_cells = _cells(_ended(repair_sf), t, repair_splits)
    repairs = _lattice(*repair_cells)
    # A unit dead on arrival and replaced in no time is renewed at that
    # instant: the cycle's atom at 0, ``a0``. Each start is then
    # ``1 / (1 - a0)`` units at that instant (a geometric series), and the
    # rest of the cycle is ``rest / (1 - a0)``.
    a0 = atom * repair_cells[0]
    per_start = 1.0 / (1.0 - a0)

    # The unit at 0: up, new or with what is left of its life and its
    # maintenance due sooner; or down, and then one is put in as new, by
    # ``put_in1`` later on. From new, the units at 0 are the first unit's, at
    # that ``weight``, at 0 exactly (as one put in after no time is).
    # ``first_due`` and ``first_survive``: when its maintenance is due, and
    # the probability that it reaches it.
    as_new = first is None or first.cdf is None
    put_in1, weight = np.zeros(size), 1.0
    if as_new and not alone:
        weight = per_start
    left = again = None
    if first is not None and first.down_sf is not None:
        left = first.down_sf, first.down_splits
    if until_live is not None:
        again = until_live.time
    # What may keep it from being in at 0: what is ``left`` of a down time,
    # and as after any maintenance, until one that is live is in (``again``).
    delays = [time for time in (left, again) if as_new and time is not None]
    if delays:
        at_0 = 1.0
        for time in delays:
            cells = _cells(_ended(time[0]), t, time[1])
            each = _lattice(*cells)
            put_in1 = convolve(put_in1, each) if at_0 < 1.0 else each
            at_0 *= cells[0]
        put_in1[0] -= at_0
        weight *= at_0
    first_cdf: Optional[Callable] = None
    first_pdf: Optional[Callable] = None
    first_splits: Any = ()
    first_due: Optional[float] = None
    first_survive = 0.0
    if as_new:
        if weight > 0.0:
            first_cdf, first_splits = _weighted(fail_cdf, weight), fail_splits
            if up_pdf is not None:
                first_pdf = _weighted(up_pdf, weight)
        if preventive > 0.0:
            first_due = limit
            first_survive = preventive * (1.0 if delays else weight)
    else:
        assert first is not None
        first_cdf, first_splits = first.cdf, first.splits
        first_pdf = first.pdf
        due = np.inf if first.due is None else max(float(first.due), 0.0)
        if due <= t[-1]:
            assert first.cdf is not None
            F_due = float(first.cdf(np.array([due]))[0]) if due else 0.0
            first_cdf = _capped(first.cdf, due, F_due)
            first_splits = np.append(np.asarray(first.splits), due)
            first_due, first_survive = due, 1.0 - F_due
        if preventive > 0.0 and switch is None:
            # Those put in after it come to their age, if it never does (or
            # not on the grid): they are followed as those after one that
            # all but never does.
            first_due = min(due, 2.0 * float(t[-1]))
            first_survive = max(first_survive, _LEAST)

    # The first unit's failure times: its lattice, and its cells with the
    # atoms of a lifetime that ends at a few exact times kept apart (dips),
    # the rest a density.
    atom1, mass1, position1 = weight * atom, weight * mass, position
    fails1 = weight * fails
    exact: list = []
    if first_cdf is not None:
        if not as_new:
            atom1, mass1, position1 = _cells(first_cdf, t, first_splits)
            fails1 = _lattice(atom1, mass1, position1)
        exact = _atoms(first_cdf, first_splits, t[-1])
        if not 0 < len(exact) <= _MAX_ATOMS:
            exact = []
        spread_cdf = _without(first_cdf, exact)
        if exact:
            _, mass1, position1 = _cells(spread_cdf, t, first_splits)
    slopes1 = mass1 * 3.0 * (2.0 * position1 - 1.0)
    due1 = np.inf if first_due is None else first_due
    fails_at: Optional[Callable] = None
    if first_pdf is not None and not exact:
        fails_at = _until(first_pdf, due1)

    # The probability of being down on the grid, and its parts, kept for how
    # it goes between the points (GridCurve).
    down = np.zeros(size)
    terms: list = []
    weights: Dict[int, tuple] = {}

    def add(term: _Term) -> None:
        """Add ``term`` to the probability of being down, on the grid
        with the down time's survival weights (see ``_survival_weights``):
        a cell's linear density, ``mass + slope (2 s / h - 1)``, by the
        cell's flat and slope weights, the slope part's mean being twice its
        weight's (see ``_lag_kernels``); a point's mass by its hat."""
        terms.append(term)
        if id(term.sf) not in weights:
            weights[id(term.sf)] = _survival_weights(term.sf, t, term.splits)
        flat, slope, hat = weights[id(term.sf)]
        if term.slopes is None:
            down[:] += convolve(term.weights, hat)
        else:
            down[1:] += convolve(term.weights, flat, n) + convolve(
                2.0 * term.slopes, slope, n
            )

    def first_repairs(sf: Callable, splits) -> list:
        """The first unit's repairs, of a time with survival function
        ``sf``: added to the grid, from its failures' continuous
        distribution, but for those that start at an exact time (of a unit
        dead on arrival, or a lifetime that ends at one): exact dips, however
        short they are."""
        failures = spread_cdf, first_splits, fails_at
        add(_Term(mass1, slopes1, sf, splits, *failures))
        dead = [(atom1, 0.0, sf, splits)] if atom1 > 0.0 else []
        return dead + [(jump, at, sf, splits) for at, jump in exact]

    dips: list = []
    if alone:
        dips = first_repairs(*repair)
        due = 0.0 if first_due is None else first_due
        stop, bent = int(np.rint(due / step)), None
        if 0 < stop < n and abs(stop * step - due) <= 1e-9 * step:
            # Its failures stop at its age, on a point of the grid: the
            # repairs then under way are kept apart (those of failures since
            # a grid's length before, at most: at one rate for as long as a
            # far longer repair lasts, there would be far more of them than
            # there are, and those would be lost in their rounding).
            bent = Stopped(
                stop * step,
                (mass1[stop - 1] + slopes1[stop - 1]) / step,
                2.0 * slopes1[stop - 1] / step**2,
                Remaining(repair_sf, np.minimum(repair_splits, t[-1])),
            )
        return GridCurve(
            step,
            down[:-1],
            terms,
            lambda x: spread_cdf(x) - spread_cdf(np.zeros(1)),
            dips,
            bent=bent,
        )

    maintains = np.zeros(size)
    if preventive > 0.0:
        maintains = _atom_lattice(preventive, limit, t)
    # How long a maintenance takes, and then until a live unit is in.
    lasting: list = []
    if maintenance_sf is not None and (
        preventive > 0.0 or first_survive > 0.0
    ):
        cells = _cells(_ended(maintenance_sf), t, maintenance_splits)
        lasting.append(_lattice(*cells))
    if again is not None:
        lasting.append(_lattice(*_cells(_ended(again[0]), t, again[1])))
    # The first unit's maintenance (the units at 0's, from new).
    maintains1 = weight * maintains
    if delays:
        maintains1 = maintains1 + per_start * convolve(put_in1, maintains)
    elif not as_new:
        maintains1 = np.zeros(size)
        if first_survive > 0.0:
            assert first_due is not None
            maintains1 = _atom_lattice(first_survive, first_due, t)

    def maintained(lattice: np.ndarray) -> np.ndarray:
        """The renewals after the maintenance of ``lattice``'s starts."""
        for time in lasting:
            lattice = convolve(lattice, time)
        return lattice

    def repaired(cells: tuple) -> np.ndarray:
        """A new unit's renewal by a failure and a repair of ``cells`` (but
        for ``a0``)."""
        after = convolve(spread_fails, _lattice(*cells))
        return after + atom * _lattice(0.0, *cells[1:])

    def renewals(cycle: np.ndarray) -> np.ndarray:
        """``delta_0`` and the renewals after it, of ``cycle``."""
        one_minus = -cycle
        one_minus[0] += 1.0
        return _series_inverse(one_minus, size)

    # Renewals: u = delta_0 + u * cycle, ``u = (delta_0 + R) / (1 - a0)``
    # with ``R = r * (1 - r)^-1`` the renewals of the rest of the cycle
    # ``r = rest / (1 - a0)``,
    # the atom at 0 the first unit's. From a state, they follow the first
    # unit's cycle: its failure and repair, or its maintenance; or what is
    # left of its down time.
    by_failure = repaired(repair_cells)
    rest = by_failure
    if preventive > 0.0:
        rest = rest + maintained(maintains)
    inverse = renewals(per_start * rest)

    def failed1(cells: tuple) -> np.ndarray:
        """The renewal by a failure and a repair of ``cells`` of the first
        unit, if one is up at 0."""
        if first_cdf is None:
            return np.zeros(size)
        if as_new:
            return weight * repaired(cells)
        return convolve(fails1, _lattice(*cells))

    # The units put in as the first one's down time at 0 is over (``put_in1``)
    # and those that each reach their age, one after another, put in after the
    # first's maintenance (``planned``); and the ``others``.
    planned = np.zeros(size)
    after1 = failed1(repair_cells)
    if first_survive > 0.0:
        along = renewals(per_start * maintained(maintains))
        planned = convolve(maintained(maintains1), along)
    on_plan = put_in1 + planned
    others = after1 + per_start * convolve(on_plan, by_failure)
    others = convolve(others, inverse)
    later = per_start * (on_plan + others)
    # The units put in later, by their lives, and how fast each fails.
    starts = [later]
    lives = [
        _Units(fail_cdf, fail_splits, fails, atom, up_pdf, limit, preventive)
    ]
    if switch is not None:
        at, cdf2, splits2, pdf2 = switch
        cycle = rest.copy()
        cycle[0] += a0
        atom2, mass2, position2 = _cells(cdf2, t, splits2)
        fails2 = _lattice(atom2, mass2, position2)
        starts = [
            *_switched(
                t,
                float(at),
                later,
                after1 + put_in1,
                cycle,
                convolve(fails2, repairs),
                convolve,
            )
        ]
        lives.append(_Units(cdf2, splits2, fails2, atom2, pdf2, np.inf, 0.0))
    unit1 = None
    if first_cdf is not None:
        unit1 = _Units(
            first_cdf,
            first_splits,
            fails1,
            atom1,
            first_pdf,
            due1,
            weight * preventive if as_new else first_survive,
        )

    # When they are maintained: the n-th after the first at ``first_due``
    # plus n ages and n maintenance times, for n up to ``count`` (past it,
    # beyond the grid or all but never).
    chain, count = None, 0
    schedule: Any = None
    if plan is not None:
        chain, follow, schedule, split = plan
        count = chain.count
    elif (
        first_survive > 0.0
        or until_live is not None
        or successors
        or (by_itself and delays)
    ):
        # (None at all, if no maintenance is due on the grid.)
        count, within = -1, float(t[-1])
        if first_survive > 0.0:
            assert first_due is not None
            # (One put in after the first has failed may come to its age
            # before the first would have, and is likelier to if that is old.)
            soonest = first_due if as_new else min(first_due, limit)
            likeliest = max(first_survive, 0.0 if as_new else preventive)
            count = 0
            if preventive > 0.0:
                on_plan_for = within - (0.0 if as_new else soonest)
                count = max(int(np.floor(on_plan_for / limit)) - as_new, 0)
            if 0.0 < preventive < 1.0:
                ever = np.log(1e-15 / likeliest) / np.log(preventive)
                count = min(count, int(max(ever, 0.0)))
            if not delays:
                within -= soonest
        chain = ChainDips(
            limit,
            preventive,
            maintenance_sf,
            maintenance_splits,
            count,
            first_due=first_due,
            first_survive=first_survive,
            within=within,
            until_live=until_live,
            as_new=as_new,
            start=left,
        )
    # Those on schedule are followed by themselves until each has failed and
    # been repaired once (see ``_on_schedule``): the grid has the ``units``
    # put in after a failure, and the maintenance of those of them that have
    # failed twice (``held``).
    life = up_cdf, up_splits, up_pdf
    life1 = None
    if not as_new and first_cdf is not None:
        life1 = first_cdf, first_splits, first and first.pdf
    units, held = later, None
    if chain is not None:
        if plan is None:
            split = repair, None
            if limit <= t[-1]:
                split = parted(*repair, limit, float(t[-1]))
            follow = resolved(chain, step)
            schedule = on_schedule(
                chain,
                follow,
                preventive,
                life1,
                life,
                split[0],
                step,
                float(t[-1]),
                None if first is None else first.later.unit,
            )
            plan = chain, follow, schedule, split
        # (Of a grid that ends before the age, no repair is so long.)
        brief, long = repair, None
        if limit <= t[-1] or served is not None:
            brief, long = split
        units = others
        if first_survive > 0.0 or successors:
            once1, once = after1, by_failure
            if long is not None:
                cells = _cells(_ended(brief[0]), t, brief[1])
                once1, once = failed1(cells), repaired(cells)
            followed = once1 = once1 + convolve(put_in1, once)
        if first_survive > 0.0:
            once = convolve(planned, once)
            followed = convolve(once1 + once, along)
            if follow < count:
                # What comes after the last maintenance followed is the
                # grid's.
                cycle = maintained(maintains)
                past = _power(cycle, follow, convolve)
                late = convolve(convolve(once1, cycle) + once, along)
                followed = followed - convolve(late + follow * once, past)
                late = convolve(planned, past)
                units, on_plan = others + late, on_plan - late
            held = convolve(others - followed, maintains)
        if served is not None:
            # Of one that its tasks restore, the same once it has failed in a
            # phase that is followed by itself; the phases after those are the
            # grid's.
            put_in = put_in1.copy()
            put_in[0] += weight
            cells = _cells(_ended(brief[0]), t, brief[1])
            followed = convolve(put_in, phases.now)
            followed = convolve(followed, _lattice(*cells))
            after = others - followed
            held = convolve(after, phases.tasks)
            held += convolve(followed, phases.late_tasks)
            if served.tasks.every is not None:
                replacing = convolve(after, phases.replacing)
                replacing += convolve(followed, phases.late_replacing)
    elif preventive > 0.0:
        held = convolve(later, maintains)

    # What is left of the down time that it starts in is exact.
    if left is not None:
        dips.append((1.0, 0.0, *left))
    if first_cdf is not None and schedule is None:
        dips += first_repairs(*repair)
    # Later units, through the grid.
    renewed = [(units, fail_cdf, atom)]
    later_failures = convolve(units, fails)
    if switch is not None:
        renewed = [(starts[0], fail_cdf, atom), (starts[1], cdf2, atom2)]
        later_failures = convolve(starts[0], fails)
        later_failures += convolve(starts[1], fails2)
    add(_Term(later_failures, None, *repair))
    late, late_by = np.zeros(size), np.zeros(size)
    if served is not None and len(phases.begin):
        late = convolve(put_in, phases.late)
        spread_late, late_by = late, _running(late)
        k = int(np.rint(phases.begin[0] / step))
        if served.new.fixed is not None and (
            abs(k * step - phases.begin[0]) <= 1e-9 * step
        ):
            # Each starts on a point of the grid, where it bends.
            at_points, bend_there = np.zeros((2, size - 1))
            at_points[k:], bend_there[k:] = mass1[k:], slopes1[k:]
            add(_Term(at_points, bend_there, *brief))
            spread_late = convolve(put_in1, phases.late)
            late_by = np.append(0.0, np.cumsum(at_points)) + _running(
                spread_late
            )
        add(_Term(spread_late, None, *brief))
        later_failures = later_failures + late
    if schedule is not None and long is not None:
        # The rest of the longer repairs of those on schedule.
        if first_cdf is not None:
            dips += first_repairs(*long)
        add(_Term(convolve(on_plan, fails), None, *long))
    if again is not None and held is not None and served is None:
        # After the maintenance, until a live one is in.
        over = held if maintenance_sf is None else convolve(held, lasting[0])
        add(_Term(over, None, *again))
    # Down in a repair, after a failure (the rest is maintenance).
    failed, failed_terms, repairs_dips = down.copy(), list(terms), dips
    if first is not None and first.maintenance:
        repairs_dips = dips[1:]
    if maintenance_sf is not None and held is not None:
        add(_Term(held, None, maintenance_sf, maintenance_splits))
    alone1 = chain is None or not chain.first
    if maintenance_sf is not None and first_survive > 0.0 and alone1:
        # The first unit's, at exactly ``first_due``, however short it is.
        maintenance = (maintenance_sf, maintenance_splits)
        dips = dips + [(first_survive, first_due, *maintenance)]
    # At 0 exactly the unit is down only if dead on arrival: a dip.
    down[0] = failed[0] = 0.0

    def renewed_failures(x: np.ndarray) -> np.ndarray:
        """The later units' expected failures before each time ``x`` in
        the first cell: those of the units started at 0, by their own CDF,
        so that a tiny count keeps its digits, and the units dead on
        arrival, spread over the hats of the cell's two points."""
        s = x / t[1]
        out = np.zeros(len(x))
        for starts, cdf, dead in renewed:
            hats = starts[0] * s * (2.0 - s) + 0.5 * starts[1] * s**2
            out += starts[0] * (cdf(x) - dead) + dead * hats
        return out

    def first_failures(x: np.ndarray) -> np.ndarray:
        """And the first unit's, but for those of its dips, or followed
        apart."""
        out = renewed_failures(x)
        if first_cdf is not None and schedule is None:
            out += spread_cdf(x) - spread_cdf(np.zeros(1))
        return out

    repaired_apart: list = []
    if chain is not None and schedule is not None:
        repaired_apart.append(schedule.repairs)
        if until_live is not None:
            repaired_apart += [chain.dead, schedule.waiting]
    followed_apart = list(repaired_apart)
    if maintenance_sf is not None and chain is not None:
        followed_apart.append(chain.maintenance)
        if schedule is not None:
            followed_apart.append(schedule.under_way)
    curve = GridCurve(
        step, down[:-1], terms, first_failures, dips, followed=followed_apart
    )
    curve.plan = plan
    if maintenance_sf is not None or (first is not None and first.maintenance):
        # Down in a repair alone, on the same grid, for the split of its
        # downtime into planned and unplanned.
        curve.failed_curve = GridCurve(
            step,
            failed[:-1],
            failed_terms,
            first_failures,
            repairs_dips,
            followed=repaired_apart,
        )
    soon = None
    if switch is None:
        own = None
        if not as_new:
            assert first is not None and first.cdf is not None
            own = first.cdf, first.splits, due if due <= t[-1] else None
        soon = moments(
            t[:-1],
            (up_cdf, up_splits),
            repair,
            (fails1 + later_failures)[:-1],
            limit if preventive > 0.0 else None,
            maintenance_sf and (maintenance_sf, maintenance_splits),
            again,
            own,
            left if as_new else None,
            (
                (until_live.fixed, until_live.dead)
                if until_live is not None and until_live.fixed
                else None
            ),
        )
    if soon is not None:
        curve.follow_soon(soon)
    if successors:
        assert plan is not None
        theirs = repair, 0.0
        if until_live is not None:
            theirs = until_live.repair, until_live.odds
        own1 = None
        if not as_new:
            assert first is not None and first.cdf is not None
            own1 = first.cdf, first.splits, first.pdf
        work = None
        if maintenance_sf is not None:
            work = maintenance_sf, maintenance_splits
        curve.kept = Kept(
            t,
            plan,
            others - followed,
            life,
            own1,
            None if first is None else first.due,
            theirs[0],
            work,
            theirs[1],
            left,
            first is not None and first.maintenance,
            soon,
        )
    if stages is not None:
        # In each stage: the first unit by its own age, the later ones by
        # the renewals, each point's spread over its hat, against the
        # integrals of the probability at each age, which a stage left in
        # less than a step bends within the cells (most of all the first).
        bends = step * 0.5 ** np.arange(1, 24)
        occupied = [
            _survival_weights(row, t, bends)[2]
            for row in _rows_of(stages, len(np.asarray(stages(t[:1]))))
        ]
        first_stages = _weighted(stages, weight)
        if not as_new:
            assert first is not None
            first_stages = first.stages or (
                lambda x: np.zeros((len(occupied), np.size(x)))
            )
        curve.stages = StageCurves(
            t[:-1],
            first_stages,
            np.vstack(
                [np.maximum(convolve(later, row), 0.0) for row in occupied]
            )[:, :-1],
        )
    if not counts:
        return curve
    # The later units' failures before each grid point: the renewals
    # against the life's exact CDF there (a unit renewed at the point
    # itself, spread over its hat, is dead on arrival before it half the
    # time; at 0, over the first cell alone, never: see ``_running``).
    spectra.clear()  # (no more is convolved on this grid)
    later_lived = np.zeros(size)
    for put_in, cdf, dead in renewed:
        lived = np.array(cdf(t), dtype=float)
        lived[0] = 0.5 * dead
        # Summed directly, not by FFT, whose rounding is of the largest
        # count, not of each.
        later_lived += _direct(put_in, lived)
    later_lived += late_by
    later_lived[0] = 0.0
    first_atoms = list(exact)
    if first_cdf is not None and atom1 > 0.0:
        first_atoms.insert(0, (0.0, atom1))
    if served is not None:
        # (What is followed by itself has the first unit's failures too.)
        first_cdf, unit1 = None, None
    maintaining = [] if again is None else [again]
    if maintenance_sf is not None:
        maintaining.append((maintenance_sf, maintenance_splits))

    @cache
    def sure() -> float:
        """When a unit can first fail, if repairs vary and none can for some
        time: so many may from then on that a grid is not close beside it."""
        if until_live is None or until_live.fixed is not None:
            return np.inf
        begins = [_guaranteed(up_cdf, up_splits, t)]
        if first_cdf is not None:
            begins.append(_guaranteed(first_cdf, first_splits, t))
        return min(begins) or np.inf

    # (Worked out when it is asked for. Dead ones followed as they are, before
    # any is maintained, are not told apart by when they are put in.)
    as_they_are = until_live is None and atom > 0.0
    # (One restored by its tasks is put in after a repair alone.)
    out = curve if served is None else curve.failed_curve or curve
    intensity = partial(
        _failure_intensity,
        t,
        unit1,
        first is None,
        delays,
        lives,
        starts,
        repair,
        maintaining,
        None if switch is None else float(switch[0]),
        None if schedule is None or as_they_are else units,
        None if served is None else (late, phases.begin),
    )
    curve.unit_events = UnitEvents(
        t[:-1],
        first_cdf if first_cdf is not None else (lambda x: np.zeros(len(x))),
        first_atoms,
        float(repair_sf(np.zeros(1))[0]),
        np.maximum(later_lived, 0.0)[:-1],
        later_failures[:-1],
        renewed_failures,
        intensity,
        others=None if held is None else held[:-1],
        chain=chain,
        schedule=schedule,
        maintenance_drop=(
            None
            if maintenance_sf is None
            else float(maintenance_sf(np.zeros(1))[0])
        ),
        first_maintenance=(
            (first_due, first_survive)
            if first_due is not None and alone1
            else None
        ),
        again=atom1 - atom if first is None else 0.0,
        arrivals=(
            None
            if until_live is None
            else _Arrivals(
                until_live.odds,
                until_live.dead if first is None else 0.0,
                1.0 if as_new else 0.0,
                out._own_down,
                lambda x: out._own_derivative(x, step),
                given,
                (
                    min(limit, limit if first_due is None else first_due)
                    if served is None
                    else 0.0
                ),
                sure,
            )
        ),
    )
    curve.unit_events.soon = soon
    if served is not None:
        curve.unit_events.renewing = False
        if served.tasks.every is not None:
            curve.unit_events.replacing = served.replacing(replacing[:-1])
    return curve


def _moments(sf: Callable, t: np.ndarray, splits) -> Tuple[float, float]:
    """The mean and variance of a time with survival function ``sf``, all
    but none of which falls after ``t[-1]``."""
    mean = float(_cell_integrals(sf, t, splits).sum())
    second = 2.0 * float(_cell_integrals(lambda s: s * sf(s), t, splits).sum())
    return mean, max(second - mean**2, 0.0)


def _cubic(values: np.ndarray, position: np.ndarray) -> np.ndarray:
    """``values`` at the points ``position`` steps into a grid, by 4-point
    Lagrange interpolation: they start a step before the grid, and end a step
    after it."""
    j = np.clip(np.floor(position).astype(int), 0, len(values) - 4)
    u = position - j
    return (
        -u * (u - 1.0) * (u - 2.0) / 6.0 * values[j]
        + (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0 * values[j + 1]
        - (u + 1.0) * u * (u - 2.0) / 2.0 * values[j + 2]
        + (u + 1.0) * u * (u - 1.0) / 6.0 * values[j + 3]
    )


def _cubic_slope(values: np.ndarray, position: np.ndarray) -> np.ndarray:
    """The rate of change of ``_cubic(values, position)`` in ``position``:
    the derivative of the same 4-point Lagrange interpolation."""
    j = np.clip(np.floor(position).astype(int), 0, len(values) - 4)
    u = position - j
    return (
        -(3.0 * u**2 - 6.0 * u + 2.0) / 6.0 * values[j]
        + (3.0 * u**2 - 4.0 * u - 1.0) / 2.0 * values[j + 1]
        - (3.0 * u**2 - 2.0 * u - 2.0) / 2.0 * values[j + 2]
        + (3.0 * u**2 - 1.0) / 6.0 * values[j + 3]
    )


def _density(sf: Callable, u: np.ndarray, splits) -> np.ndarray:
    """The density at each ``u >= 0`` of a time with survival function
    ``sf`` (quantiles ``splits``): its differences over a millionth of the
    time's own scale (its median, or ``u``), or over a thousandth of a ``u``
    so small that this is less (many repairs may end almost as soon as they
    start), central where they fit between
    the quantiles either side of ``u`` (and 0), as across one a fixed time
    would show its end as a density. Where they do not, they are one-sided,
    second order: back from a quantile just ahead, if there is room after 0,
    else on. A down time far shorter than a curve's grid step is
    differentiated as finely as a long one (see ``GridCurve.derivative``). So
    soon that next to none are over, the differences are its CDF's. At 0 it is
    the limit just after (without end, where many are over almost at once);
    and as good as that for a millionth of the scale, if they start to be over
    at a rate (what is left of a repair is told no more finely than how long
    it has taken). One that is never over before some least time starts from
    there: at that very instant it is the limit just after."""
    u = np.asarray(u, dtype=float)
    known = getattr(sf, "density", None)
    if known is not None:
        return known(u)
    knots = np.asarray(splits, dtype=float)
    first = _time_range(sf, knots)[0]
    if first > 0.0:
        sf, u, knots = _from(sf, first), u - first, knots - first
    before, u = u < 0.0, np.maximum(u, 0.0)
    knots = knots[knots > 0.0]
    typical = float(np.median(knots)) if knots.size else 0.0
    ended, least = _ended(sf), 1e-6 * max(typical, 1e-300)
    begins, soon = None, u <= least
    if soon.any():
        begins = _Time.of(ended, least)
        if begins.power == 1.0:
            u = np.where(soon, 0.0, u)
    h = 1e-6 * np.maximum(np.maximum(u, typical), 1e-300)
    h = np.where(u > 0.0, np.minimum(h, 1e-3 * u), h)
    h = np.maximum(h, _FEW * np.spacing(first))
    edges = np.concatenate([[0.0], np.unique(knots), [np.inf]])
    after = np.searchsorted(edges, u, side="right")
    behind, ahead = u - edges[after - 1], edges[after] - u
    central = (behind >= h) & (ahead > h)
    out = np.empty(u.shape)

    def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The chance that it ends after each ``a`` and by ``b``."""
        left, some = sf(a), ended(b)
        return np.where(some < 0.5, some - ended(a), left - sf(b))

    def told(since: np.ndarray) -> np.ndarray:
        """Each time ``since`` the least, to the rounding of the time."""
        return (first + since) - first

    if central.any():
        a, b = (told(u[central] + by * h[central]) for by in (-1.0, 1.0))
        out[central] = between(a, b) / (b - a)
    if (~central).any():
        v = u[~central]
        back = (ahead <= h) & (behind >= 2.0 * h)
        k = np.where(back, -h, h)[~central]
        near, far = told(v + k) - v, told(v + 2.0 * k) - v
        out[~central] = (
            between(v, v + near) * far / near
            - between(v, v + far) * near / far
        ) / (far - near)
    if begins is not None and begins.power != 1.0:
        out[u == 0.0] = begins.starts
    return np.where(before, 0.0, out)


def last_test(
    x: np.ndarray,
    first: float,
    interval: float,
    since: float = 0.0,
    strictly: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each time ``x``, how many tests there are by then (``strictly``
    before it), the first at ``first`` and one every ``interval`` after it
    (see ``since_block``), and the time since the last of them; with none
    yet, since a time ``since`` before 0."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        after = since_block(x, first, interval)
        n = np.where(after >= 0.0, block_place(after, interval) + 1.0, 0.0)
        after = after - (n - 1.0) * interval
    if strictly:
        on = (n > 0.0) & (after <= 0.0)
        n, after = np.where(on, n - 1.0, n), np.where(on, interval, after)
    after = np.where(n > 0.0, np.clip(after, 0.0, interval), x + since)
    return n, after


def _tested_knots(
    rate: float, first: float, interval: float, start: float, stop: float
) -> np.ndarray:
    """The tests in ``[start, stop]`` as ``last_test`` counts them (the first
    at ``first`` and one every ``interval`` after it, and that before it),
    and times between them no more than a quarter of ``1 / rate`` apart."""
    pieces = max(1, int(np.ceil(4.0 * rate * interval)))
    # (One more at each end: the divisions are rounded.)
    lo = max(int(np.floor((start - first) / interval)) - 1, -1)
    hi = int(np.floor((stop - first) / interval)) + 1
    tests = chain_due(first, interval, np.arange(lo, hi + 1))
    between = interval * (np.arange(pieces) / pieces)
    times = (tests[:, None] + between[None, :]).ravel()
    return times[(times >= start) & (times <= stop)]


class _GridPart:
    """A curve's part on its grid, as ``_rates.differences`` takes a curve:
    its probability of being down (``down_at``), the times it bends other
    than on its grid (``breaks``) and its grids."""

    def __init__(self, down_at: Callable, breaks: Callable, grids: list):
        self.down_at = down_at
        self.breaks = breaks
        self._grids = grids

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def grids(self) -> list:
        return self._grids


def chain_due(first_due: float, age: float, n):
    """When the ``n``-th of the units that each reach their age after the
    first (whose maintenance is due at ``first_due``) is due, but for the
    maintenance times before it: ``first_due + n age``, or ``(n + 1) age``
    from new (as block times are multiples of their interval)."""
    n = np.asarray(n, dtype=float)
    if first_due == age:
        return (n + 1.0) * age
    return first_due + n * age


def _beside(since: np.ndarray, own, x: np.ndarray, at) -> np.ndarray:
    """``since``, the times ``x`` on another clock but for rounding: before,
    at or after the times ``own`` there as ``x`` are before, at or after
    ``at``, the same times on theirs."""
    since = np.where(
        x > at, np.maximum(since, np.nextafter(own, np.inf)), since
    )
    since = np.where(
        x < at, np.minimum(since, np.nextafter(own, -np.inf)), since
    )
    return np.where(x == at, own, since)


def nearest(times: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Which of ``times``, in order, is the nearest to each ``x``."""
    return np.searchsorted(0.5 * (times[:-1] + times[1:]), x)


def _among(since: np.ndarray, own, x: np.ndarray, at) -> np.ndarray:
    """``since``, the times ``x`` on another clock but for rounding: before,
    at or after each of the times ``own`` there, in order, as ``x`` are
    before, at or after ``at``, the same times on theirs. (At several that
    are one time on theirs, they are at the last.)"""
    after = np.searchsorted(at, x, side="right")
    for near in (np.maximum(after - 1, 0), np.minimum(after, len(at) - 1)):
        since = _beside(since, own[near], x, at[near])
    return since


def since_start(x: np.ndarray, start, lengths) -> np.ndarray:
    """How long after ``start`` (one time, or with one length one for each)
    each time ``x`` is: before, at or after each of ``lengths`` (in order) as
    ``x`` is before, at or after ``start`` and that length together (the
    difference, rounded, may not be)."""
    since = np.asarray(x - start, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    if lengths.size > 1:
        return _among(since, lengths, x, start + lengths)
    for own in lengths:
        since = _beside(since, own, x, start + own)
    return since


def _nearest_block(
    since: np.ndarray, first: float, interval: float
) -> Tuple[np.ndarray, np.ndarray]:
    """The block time nearest to each time ``since`` the first of them,
    ``first`` after the unit's start: since the first too, and since the
    start."""
    n = np.maximum(np.round(since / interval), 0.0)
    return n * interval, chain_due(first, interval, n)


def since_block(x: np.ndarray, first: float, interval: float) -> np.ndarray:
    """How long after a unit's first block time, ``first`` after its start,
    each time ``x`` is: before, at or after each of its block times as ``x``
    is before, at or after the time that one falls at (see ``chain_due``; the
    difference, rounded, may not be)."""
    since = np.asarray(x - first, dtype=float)
    own, at = _nearest_block(since, first, interval)
    return _beside(since, own, x, at)


def block_place(since: np.ndarray, interval: float) -> np.ndarray:
    """The interval that each time ``since`` the first block time falls in:
    the ``k``-th block time, ``k * interval``, starts the ``k``-th."""
    k = np.maximum(np.floor(since / interval), 0.0)
    # Rounding in the division: one more or one fewer.
    k = np.where((k + 1.0) * interval <= since, k + 1.0, k)
    return np.where((k >= 1.0) & (k * interval > since), k - 1.0, k)


class _Passing:
    """Units that each spend a random time somewhere, on a grid of
    ``step``: the time's survival function ``sf`` (quantiles ``splits``)
    over ``cells`` cells of it, in which it is over (``whole``) or may not
    be.

    Those that come in a cell do so at a linear density, ``mass + slope (2 x
    - 1)`` a step at ``x`` of the way across it (see ``_Term``), and those
    that leave are given the density with each cell's own mass and mean. So
    nothing is spread to before it happens, and the distribution of a sum of
    such times is off by the fourth power of the step."""

    def __init__(
        self, sf: Callable, splits, step: float, cells: int, whole: bool
    ):
        t = step * np.arange(cells + 1)
        # By the chances that they are not over; or that they are, while few
        # are by the end: what little is over in a cell then keeps its digits.
        chance, before, after = sf, 1.0, 0.0
        if _ended(sf)(t[-1:])[0] < 0.5:
            chance, before, after = _ended(sf), 0.0, 1.0
        at = np.asarray(chance(t), dtype=float)
        moments = _sf_moments(chance, t, t[:-1], step, splits) / step
        if whole:
            # (The few not over by the end of the last cell are over in it.)
            at[-1] = after
        #: The chance that the time is none, and the masses and slopes (a
        #: row each) of the others of units that all come at 0.
        self.none = abs(before - float(at[0]))
        self.first = (before - after) * np.array(
            [
                at[:-1] - at[1:],
                3.0 * (2.0 * moments[0] - at[:-1] - at[1:]),
            ]
        )
        # Of units that come in a cell, how many have left by the ends of
        # the cell a lag later, and on average over it: that chance's moments
        # over the cell of lags before that one (nothing is over before it
        # starts) and over it. (Those that come late in a cell leave up to one
        # cell more later than the time is long.)
        even = np.array([1.0, 0.5, 1.0 / 3.0])
        over = np.column_stack([before * even, moments, after * even])
        (p0, p1, p2), (c0, c1, c2) = over[:, :-1], over[:, 1:]
        tilt = (p0 - 2.0 * p1) - (c0 - 2.0 * c1)
        self._kernels = (before - after) * np.array(
            [
                [p0 - c0, tilt],
                [
                    -3.0 * tilt,
                    3.0 * (4.0 * p1 - 2.0 * p2 - p0 - c0 + 2.0 * c2),
                ],
            ]
        )
        self._known: Dict[int, np.ndarray] = {}

    def leaving(self, coming: np.ndarray) -> np.ndarray:
        """The masses and slopes of the units that leave in each cell, from
        those of the units ``coming``: none in the cells at both ends of
        which the product tells nothing but its own rounding, so that a sum of
        such times ends where it does."""
        from scipy import fft

        cells = coming.shape[1] + self._kernels.shape[2] - 1
        length = fft.next_fast_len(cells, real=True)
        if length not in self._known:
            self._known[length] = fft.rfft(self._kernels, length)
        product = np.einsum(
            "ijk,jk->ik", self._known[length], fft.rfft(coming, length)
        )
        out = fft.irfft(product, length)[:, :cells]
        # (It is about as large in every cell, up or down by chance.)
        rounding = np.linalg.norm(self._kernels) * np.linalg.norm(coming)
        rounding *= np.finfo(float).eps
        told = np.flatnonzero(np.abs(out[0]) > rounding)
        summed = np.abs(np.cumsum(out[0][::-1])[::-1])
        left = np.flatnonzero(
            summed > rounding * np.sqrt(np.arange(cells, 0, -1))
        )
        if told.size and left.size:
            out[:, : told[0]] = out[:, left[-1] + 1 :] = 0.0  # noqa: E203
        return out


#: The value a step before the first of so many points of a grid (1 to 4),
#: of the polynomial through them (or after the last, the last first).
_STEP_BEFORE = {
    1: np.array([1.0]),
    2: np.array([2.0, -1.0]),
    3: np.array([3.0, -3.0, 1.0]),
    4: np.array([4.0, -6.0, 4.0, -1.0]),
}


class _Fine:
    """Values on a fine grid, from ``start`` at every ``step``, read as the
    4-point Lagrange cubic of each cell (``_cubic``), and held past the
    grid's ends. They may bend there: the first cell and the last are read as
    the cubic of the four points at that end."""

    def __init__(self, start: float, step: float, values: np.ndarray):
        self.start = start
        self.step = step
        self.end = start + step * (len(values) - 1)
        past = [
            _STEP_BEFORE[len(four)] @ four
            for four in (values[:4], values[:-5:-1])
        ]
        self._values = np.concatenate([past[:1], values, past[1:]])
        self._running: Optional[np.ndarray] = None

    def __len__(self) -> int:
        """How many points it has."""
        return len(self._values) - 2

    @property
    def times(self) -> np.ndarray:
        """Its points."""
        return self.start + self.step * np.arange(len(self))

    @cached_property
    def uneven(self) -> float:
        """How far from a power of the time since its start its first steps
        go, as a part of what they add to the value there (0 if they start
        from nothing and add none at first, and without end if what they add
        to more than that is lost in its rounding). No less than the rounding
        of what the first adds, which may be the same in each: they then look
        even, and are all off by it."""
        steps = np.array([1, 2, 3, 4, 6, 8, 12, _CHAIN_FIRST])
        steps = steps[steps < len(self)]
        at_once = self._values[1]
        added = self._values[1 + steps] - at_once
        if len(steps) < 3 or not np.all(added > 0.0):
            return 0.0 if at_once == 0.0 else np.inf
        by, rise = np.log(steps), np.log(added)
        line = rise[0] + (rise[-1] - rise[0]) * by / by[-1]
        rounding = 0.5 * np.spacing(at_once) / added[0]
        return float(max(np.max(np.abs(rise - line)), rounding))

    def _position(self, y: np.ndarray) -> np.ndarray:
        """Where each time ``y`` falls on the grid, in steps."""
        last = len(self._values) - 3.0
        return np.clip((y - self.start) / self.step, 0.0, last)

    def at(self, y: np.ndarray) -> np.ndarray:
        return _cubic(self._values, self._position(y))

    def rate(self, y: np.ndarray) -> np.ndarray:
        """The rate at which they change at each time ``y``."""
        slopes = _cubic_slope(self._values, self._position(y)) / self.step
        return np.where(y < self.end, slopes, 0.0)

    def integral(self, y: np.ndarray) -> np.ndarray:
        """Their integral from the grid's start to each time ``y``, as they
        are read: over a whole cell ``(-v[j - 1] + 13 v[j] + 13 v[j + 1] -
        v[j + 2]) / 24`` steps, and over a part of one by 2-point
        Gauss-Legendre, exact for a cubic."""
        v = self._values
        if self._running is None:
            cells = 13.0 * (v[1:-2] + v[2:-1]) - v[:-3] - v[3:]
            self._running = np.append(0.0, np.cumsum(cells / 24.0))
        position = self._position(y)
        cell = np.minimum(np.floor(position), len(v) - 4.0)
        width = position - cell
        middle, node = cell + 0.5 * width, 0.5 / math.sqrt(3.0)
        part = _cubic(v, middle - width * node)
        part = 0.5 * width * (part + _cubic(v, middle + width * node))
        past = np.maximum(y - self.end, 0.0) * v[-2]
        return past + self.step * (self._running[cell.astype(int)] + part)


class _Between:
    """``values`` at some ``times`` from 0 on, which change at the ``rates``
    then, read as a function that rises or falls only as they do between them
    (``_on_schedule.Tables``), and held past the last."""

    start = 0.0
    uneven = 0.0

    def __init__(
        self, times: np.ndarray, values: np.ndarray, rates: np.ndarray
    ):
        from ._on_schedule import Tables

        self.times, self.end = times, float(times[-1])
        self._table = Tables.of([(times, values, rates)])

    def at(self, y: np.ndarray) -> np.ndarray:
        return self._table.read(0, y, 0)

    def rate(self, y: np.ndarray) -> np.ndarray:
        """The rate at which they change at each time ``y``."""
        return self._table.read(0, y, -1)

    def integral(self, y: np.ndarray) -> np.ndarray:
        """Their integral from 0 to each time ``y``."""
        return self._table.read(0, y, 1)


class _Nested:
    """A function of the time since something started, on fine grids from
    then on, the finest first (``_Fine``; or one ``_Between``): each is read
    up to its time in ``until`` (the last to any), from where the one before
    it is. It is 0 before the start, and rises at the rate ``starts`` just
    after it."""

    def __init__(self, grids: list, until: List[float], starts: float = 0.0):
        self.grids = grids
        self.until = until
        self.starts = starts
        self._lacks: Optional[List[float]] = None

    @property
    def end(self) -> float:
        """The time from which it no longer changes."""
        return self.grids[-1].end

    def _read(self, y: np.ndarray, value: Callable, side="left") -> np.ndarray:
        """``value(i, y)`` at each time ``y``, ``i`` the grid it is read on
        (from the ``"right"``: just after ``y``)."""
        out = np.zeros(len(y))
        which = np.searchsorted(self.until, y, side=side)
        for i in range(len(self.grids)):
            here = (which == i) & (y >= 0.0)
            if here.any():
                out[here] = value(i, y[here])
        return out

    def onto(self, y: np.ndarray, soon: np.ndarray) -> np.ndarray:
        """Each time ``y``, or that at which it starts, or may bend as it goes
        on on the next of its grids, or is over, from there to ``soon``, a
        rounding after it. (Not so soon after its start that this is much
        beside the time since.)"""
        turns = np.append(self.until[:-1], self.end)
        turn = np.minimum(np.searchsorted(turns, y), len(turns) - 1)
        near = np.minimum(soon - y, 1e-6 * turns[turn])
        y = np.where(np.abs(turns[turn] - y) <= near, turns[turn], y)
        return np.where((y < 0.0) & (soon >= 0.0), 0.0, y)

    def at(self, y: np.ndarray) -> np.ndarray:
        return self._read(y, lambda i, y: self.grids[i].at(y))

    @cached_property
    def _told(self) -> int:
        """The finest of its grids that a rate is read on: whose first steps
        are told from their rounding (see ``_EVENLY``)."""
        uneven = [grid.uneven for grid in self.grids]
        for i, own in enumerate(uneven[:-1]):
            least = min(uneven[i + 1 : i + 4])  # noqa: E203
            if np.isfinite(own) and own <= max(_EVENLY, 4.0 * least):
                return i
        return len(uneven) - 1

    def rate(self, y: np.ndarray) -> np.ndarray:
        """The rate at which it rises just after each time ``y``."""
        told = self._told

        def rate(i: int, y: np.ndarray) -> np.ndarray:
            return self.grids[max(i, told)].rate(y)

        out = self._read(y, rate, side="right")
        return np.where(y == 0.0, self.starts, out)

    def integral(self, y: np.ndarray) -> np.ndarray:
        """Its integral from 0 to each time ``y``, as it is read."""
        if self._lacks is None:
            # Up to where a grid is first read, the finer ones' integrals
            # take the place of its own.
            self._lacks, reached, at = [], 0.0, np.zeros(1)
            for grid, until in zip(self.grids, self.until):
                self._lacks.append(reached - float(grid.integral(at)[0]))
                if np.isfinite(until):
                    at = np.array([until])
                    reached = self._lacks[-1] + float(grid.integral(at)[0])
        lacks = self._lacks
        return self._read(y, lambda i, y: lacks[i] + self.grids[i].integral(y))

    def points(self) -> np.ndarray:
        """The points of its grids, each where it is read there."""
        out, reached = [], 0.0
        for grid, until in zip(self.grids, self.until):
            times = grid.times
            out.append(times[(times >= reached) & (times <= until)])
            reached = until
        return np.unique(np.concatenate(out))

    @cached_property
    def parts(self) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Of what is over by each time with this chance: that it is at once,
        and when it is else (but past where it is followed to): some times,
        in order, the chance of a time between each and the next, and by how
        much of itself more likely the last there is than the middle (and the
        first less so): the change of it, even, that keeps their mean. (Of
        each of ``_CHAIN_PARTS``, or of the pieces of one which that has too
        much ``_AMISS``.)"""
        times = self.points()
        chance = np.maximum.accumulate(self.at(times))
        if chance[-1] - chance[0] <= _NEVER:
            return chance[0], np.zeros(1), np.empty(0), np.empty(0)
        by = chance[0] + (chance[-1] - chance[0]) * _CHAIN_PARTS
        ends = np.interp(by, chance, times)
        by = np.maximum.accumulate(self.at(ends))
        while True:
            start, share, width = by[:-1], np.diff(by), np.diff(ends)
            whole = self.integral(ends)
            # (Before any is over it is nothing but its rounding.)
            digits = _INTEGRAL_DIGITS * np.abs(whole[1:])
            # (Where the mean is told: of far more than its last digits.)
            tilt, told = np.zeros(len(share)), share * width > 1e3 * digits
            mean = np.diff(whole)[told] / width[told]
            mean = 0.5 * share[told] - (mean - start[told])
            tilt[told] = np.clip(6.0 * mean / share[told], -1.0, 1.0)
            each = np.searchsorted(ends, times, side="right") - 1
            each = np.clip(each, 0, len(share) - 1)
            since = np.zeros(len(times))
            wide = width[each] > 0.0
            since[wide] = (times - ends[each])[wide] / width[each][wide]
            made = since * (1.0 - tilt[each] * (1.0 - since))
            off = np.abs(start[each] + share[each] * made - chance)
            first = np.searchsorted(times, ends[:-1])
            first = np.minimum(first, len(off) - 1)
            off = np.maximum.reduceat(off, first) - _AMISS * share
            amiss = off * width > digits
            # (Cut at the grids' point nearest its middle, if it has any: the
            # chance is a line from each to the next.)
            middle = ends[:-1] + 0.5 * width
            near = np.clip(np.searchsorted(times, middle), 1, len(times) - 1)
            near -= middle - times[near - 1] < times[near] - middle
            inside = (ends[:-1] < times[near]) & (times[near] < ends[1:])
            # (Of next to nothing, before the first and after the last, not.)
            cut = 1 + np.flatnonzero((amiss & inside)[1:-1])
            if not len(cut):
                return chance[0], ends, share, tilt
            ends = np.insert(ends, cut + 1, times[near[cut]])
            by = np.insert(by, cut + 1, chance[near[cut]])

    def knots(self) -> np.ndarray:
        """Times between which it is smooth, soon after its start: what
        rises from there as a power of the time is, from each time to twice
        it."""
        times = [until * _HALVED for until in self.until[:-1]]
        return np.concatenate([[0.0], *times])


class _Sum(NamedTuple):
    """How long some times come to together: the ``least`` they can and, by
    how much more it is, the chances that they are over by then (``by``) and
    that they are not (``left``), each kept as itself so that a small one
    keeps its digits. (None: they come to the least exactly.) ``before`` is
    the sum of all of them but the last, on the same grids: what one less the
    other comes to, however small, is then not lost in how they are read."""

    least: float
    by: Optional[_Nested] = None
    left: Optional[_Nested] = None
    before: Any = None

    @staticmethod
    def on(grids: list, starts: float) -> "_Sum":
        """That of these ``by`` and ``left`` (``_Fine``), each read up to a
        time (``(by, left, until)``, one after another, but those the finer
        ones before are read past), which begin to be over at the rate
        ``starts``; none, for one that comes to its least exactly."""
        if not grids:
            return _Sum(0.0)
        read = [
            grid
            for k, grid in enumerate(grids)
            if grid[2] > max((one[2] for one in grids[:k]), default=0.0)
        ]
        by, left, until = map(list, zip(*read))
        return _Sum(
            0.0, _Nested(by, until, starts), _Nested(left, until, -starts)
        )

    @staticmethod
    def read(times: np.ndarray, left: np.ndarray, rates: np.ndarray) -> "_Sum":
        """That of the chances ``left`` that they are not over by each of some
        ``times``, from 0 on, when they come to be so at the ``rates`` (see
        ``_Between``)."""
        by = _Between(times, 1.0 - left, rates)
        waiting = _Between(times, left, -rates)
        starts = float(rates[0])
        return _Sum(
            0.0,
            _Nested([by], [np.inf], starts),
            _Nested([waiting], [np.inf], -starts),
        )

    def started(self, y: np.ndarray) -> np.ndarray:
        """The chance that they are over ``y`` past the least."""
        if self.by is None:
            return np.where(y >= 0.0, 1.0, 0.0)
        return self.by.at(y)

    def waiting(self, y: np.ndarray) -> np.ndarray:
        """The chance that they are not."""
        if self.left is None:
            return np.where(y >= 0.0, 0.0, 1.0)
        return np.where(y >= 0.0, self.left.at(y), 1.0)

    def points(self) -> np.ndarray:
        """By how much more they may come to: the times that follow it."""
        return np.zeros(1) if self.by is None else self.by.points()

    def parts(self) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """The chance that they come to the least exactly, and by how much
        more they do else (see ``_Nested.parts``)."""
        if self.by is None:
            return 1.0, np.zeros(1), np.empty(0), np.empty(0)
        return self.by.parts


class Span(NamedTuple):
    """A down period that may come up, with the chance ``chance``: from
    ``begins`` after the time ``due`` to ``ends`` after it. Or so many of
    them (``numbers``), which begin ``later`` by each of some times and end
    later by each of ``until``."""

    due: float
    chance: float
    begins: _Sum
    ends: _Sum
    later: np.ndarray
    until: np.ndarray
    numbers: np.ndarray

    @property
    def together(self) -> _Sum:
        """``begins``, on the grids of ``ends``, for how much less likely the
        one is than the other by a time. (Not for what that adds up to: read
        as it is, each span's lack is the next one's.)"""
        before = self.ends.before
        if before is None or self.begins.by is self.ends.by:
            return self.begins
        return before

    def starts(self) -> np.ndarray:
        """The first time each can begin."""
        return self.due + (self.begins.least + self.later)

    def stops(self) -> np.ndarray:
        """The first time each can end."""
        return self.due + (self.ends.least + self.until)


class Spans:
    """The chance that a unit is down in one of some down periods, ``spans``
    (``Span``), which take a time of the same distribution each."""

    def __init__(self, spans: List[Span]):
        exact: List[Span] = []
        self._varying: List[Span] = []
        for span in spans:
            known = span.begins.by is None and span.ends.by is None
            (exact if known else self._varying).append(span)
        self._starts = self._stops = self._numbers = np.empty(0)
        if exact:
            starts = np.concatenate([s.starts() for s in exact])
            order = np.argsort(starts, kind="stable")
            self._starts = starts[order]
            self._stops = np.concatenate([s.stops() for s in exact])[order]
            numbers = [s.chance * s.numbers for s in exact]
            self._numbers = np.concatenate(numbers)[order]

    def _summed(
        self, x: np.ndarray, value: Callable, after: Callable, rate=False
    ):
        """The sum over those whose times vary of the chance of each times
        ``value(span, y, z)`` at each time ``x``, ``y`` and ``z`` the times
        since it can first begin and end, until it is over whatever its
        times, and ``after(span)`` from then on. (For a ``rate``, a time a
        rounding before it can is at it: see ``_Nested.onto``.)"""
        out = np.zeros(len(x))
        order = np.argsort(x, kind="stable")
        ordered = x[order]
        soon = just_after(ordered) if rate else ordered
        past = np.zeros(len(x) + 1)
        for span in self._varying:
            assert span.ends.by is not None
            level = after(span)
            chances = span.chance * span.numbers
            for start, stop, chance in zip(
                span.starts(), span.stops(), chances
            ):
                a = np.searchsorted(soon, start)
                b = np.searchsorted(ordered, stop + span.ends.by.end)
                if b > a:
                    at = ordered[a:b]
                    y, z = at - start, at - stop
                    if rate:
                        y, z = since_dates(at, start), since_dates(at, stop)
                        z = span.ends.by.onto(z, soon[a:b] - stop)
                        if span.begins.by is not None:
                            y = span.begins.by.onto(y, soon[a:b] - start)
                    out[order[a:b]] += chance * value(span, y, z)
                past[max(a, b)] += chance * level
        out[order] += np.cumsum(past)[:-1]
        return out

    def _under_way(self, x: np.ndarray, value: Callable) -> np.ndarray:
        """The sum of ``value(k, on)`` over those of exact times that are
        under way at each ``x[on]``, ``k`` which."""
        begun = np.searchsorted(self._starts, x, side="right")
        over = np.searchsorted(self._stops, x, side="right")
        out = np.zeros(len(x))
        for later in range(int((begun - over).max(initial=0))):
            on = np.flatnonzero(over + later < begun)
            out[on] += value(over[on] + later, on)
        return out

    def at(self, x: np.ndarray) -> np.ndarray:
        """The chance that one is under way at each ``x``."""

        def under_way(span: Span, y: np.ndarray, z: np.ndarray):
            # Soon after it can begin few have, and later on few are not
            # over: from the small chances, whose digits are kept.
            begins = span.together
            started = begins.started(y)
            out = started - span.ends.started(z)
            late = started >= 0.5
            out[late] = span.ends.waiting(z[late])
            out[late] -= begins.waiting(y[late])
            return out

        out = self._summed(x, under_way, lambda span: 0.0)
        return out + self._under_way(x, lambda k, on: self._numbers[k])

    def integral(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``at`` from 0 to each ``x``, exactly as it is
        read."""
        x = np.asarray(x, dtype=float)

        def of(times: _Sum, y: np.ndarray) -> np.ndarray:
            if times.by is None:
                return np.maximum(y, 0.0)
            return times.by.integral(y)

        def lasted(span: Span, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            return of(span.begins, y) - of(span.ends, z)

        def whole(span: Span) -> float:
            assert span.ends.by is not None
            end = np.array([span.ends.by.end])
            lasts = float(span.stops()[0] - span.starts()[0])
            return float(lasted(span, lasts + end, end)[0])

        out = self._summed(x, lasted, whole)
        lengths = self._numbers * (self._stops - self._starts)
        over = np.searchsorted(self._stops, x, side="right")
        out += np.append(0.0, np.cumsum(lengths))[over]
        return out + self._under_way(
            x, lambda k, on: self._numbers[k] * (x[on] - self._starts[k])
        )

    def rate(self, x: np.ndarray) -> np.ndarray:
        """The rate at which ``at`` changes at each ``x``: the derivative of
        its reading (none for exact times, between which it is constant)."""

        def of(times: _Sum, y: np.ndarray) -> np.ndarray:
            return np.zeros(len(y)) if times.by is None else times.by.rate(y)

        return self._summed(
            x,
            lambda span, y, z: of(span.begins, y) - of(span.ends, z),
            lambda span: 0.0,
            rate=True,
        )

    def beginning(self, x: np.ndarray) -> np.ndarray:
        """How many begin per unit of time at each ``x``, but for those that
        begin at exact times."""

        def begins(span: Span, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            if span.begins.by is None:
                return np.zeros(len(y))
            return span.begins.by.rate(y)

        return self._summed(x, begins, lambda span: 0.0, rate=True)

    def before(self, x: np.ndarray) -> np.ndarray:
        """How many are expected to begin before each ``x``."""

        def begun(span: Span, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            return np.where(y > 0.0, span.begins.started(y), 0.0)

        out = self._summed(x, begun, lambda span: 1.0)
        number = np.append(0.0, np.cumsum(self._numbers))
        return out + number[np.searchsorted(self._starts, x, side="left")]

    def known(self) -> Tuple[np.ndarray, np.ndarray]:
        """The times that are known exactly at which one may begin, and with
        what chances."""
        times, chances = [self._starts], [self._numbers]
        for span in self._varying:
            exactly = float(span.begins.started(np.zeros(1))[0])
            if exactly > 0.0:
                times.append(span.starts())
                chances.append(exactly * span.chance * span.numbers)
        return np.concatenate(times), np.concatenate(chances)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which many of them may begin or
        end at once."""
        parts = [self._starts, self._stops]
        for span in self._varying:
            for times, first in (
                (span.starts(), span.begins),
                (span.stops(), span.ends),
            ):
                if first.started(np.zeros(1))[0] > 0.0:
                    parts.append(times)
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times in ``[start, stop]`` between which ``at`` is smooth."""
        parts = [self._starts, self._stops]
        for span in self._varying:
            # From the least each of its two times can be (a kink, where it
            # may be over as soon), soon after it, and evenly until it is.
            assert span.ends.by is not None
            starts, stops = span.starts(), span.stops()
            lasts, begin = float(stops[0] - starts[0]), 0.0
            at = [lasts + span.ends.by.knots()]
            if span.begins.by is not None:
                at.append(span.begins.by.knots())
                begin = span.begins.by.grids[0].start
            at.append(np.linspace(begin, lasts + span.ends.by.end, 257))
            parts += [starts, stops, starts[0] + np.concatenate(at)]
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]


class _Lasting(NamedTuple):
    """A time that varies, past the least it can be: its survival function
    ``sf``, its quantiles ``splits``, the most it can be, ``top``, and the
    step ``step`` that follows its distribution."""

    sf: Callable
    splits: np.ndarray
    top: float
    step: float


def _lasting(
    sf: Optional[Callable], splits, within: float = np.inf
) -> Tuple[float, Any]:
    """A time of survival function ``sf`` (quantiles ``splits``; None: no
    time): the least it can be, and the ``_Lasting`` past that (None for a
    fixed time), whose step is told by how the time is spread ``within`` what
    is asked for of it, or where it mostly is: the few far longer times of one
    with a heavy tail may make its standard deviation many times that."""
    splits = np.asarray(splits, dtype=float)
    splits = splits[np.isfinite(splits) & (splits >= 0.0)]
    top = float(splits.max(initial=0.0))
    if sf is None or top <= 0.0:
        return 0.0, None

    def moments(end: float) -> Tuple[float, float]:
        """The mean and variance of the time, or of ``end`` if sooner."""
        inside = splits[splits <= end]
        return _moments(sf, np.linspace(0.0, end, 4097), inside)

    # A fixed time, to rounding: the variance is a difference of two
    # numbers about ``top ** 2``, so it is uncertain by a few units of
    # rounding in them (numpy 2.0 sums them to 1e-15 at a top of 5). (Up to
    # about where it mostly is: what a heavy tail reaches is so far off that
    # any time would be fixed beside it.)
    mostly = min(top, 2.0 * float(np.median(splits[splits > 0.0])))
    mean, variance = moments(mostly)
    if variance <= (1e-6 * mostly) ** 2:
        # A time known exactly is its atom's, not the mean's rounding.
        atoms = _atoms(lambda s: 1.0 - sf(s), splits, top)
        return atoms[0][0] if len(atoms) == 1 else mean, None
    least = _time_range(sf, splits)[0]
    # (A whole number of steps to the most it can be, where the chance that
    # it is over may bend.)
    reach = min(top, max(within, mostly))
    spread = math.sqrt(max(variance, moments(reach)[1]))
    top -= least
    return least, _Lasting(
        _from(sf, least),
        splits[splits > least] - least,
        top,
        top / math.ceil(top * _CHAIN_STEPS / spread),
    )


def _begins(time: _Lasting, least: float, step: float) -> _Time:
    """How a ``time``, past the ``least`` it can be, begins to be over: by so
    many of a ``step``."""
    ended = _ended(time.sf)
    at_once = float(ended(np.zeros(1))[0])
    density = getattr(time.sf, "density", None)
    if density is not None:
        rate = float(density(np.zeros(1))[0])
        if 0.0 < rate < np.inf:
            return _Time(at_once, rate * step, 1.0)

    def few(s: float) -> bool:
        return float(ended(np.array([s]))[0]) - at_once <= _FIRST_OVER

    soon = time.top if few(time.top) else last_within(few, 0.0, time.top)
    soon = max(soon, _FIRST_TOLD * float(np.spacing(least)))
    own = _Time.of(ended, soon)
    with np.errstate(over="ignore"):
        by_one = own.by_one * np.power(step / soon, own.power)
    return own._replace(by_one=float(by_one))


def _as_well_read(values: np.ndarray) -> bool:
    """Whether every other of ``values``, on a grid, tells those between them:
    by the cubic of the two either side of each, to ``_START_CLOSE``."""
    at, halfway = values[::2], values[3:-3:2]
    read = (9.0 * (at[1:-2] + at[2:-1]) - at[:-3] - at[3:]) / 16.0
    return float(np.abs(read - halfway).max(initial=0.0)) <= _START_CLOSE


def _followed(time: _Lasting) -> _Lasting:
    """``time`` with its step halved until the cubic by the points about each
    cell is, halfway across it, its chance of not being over (to
    ``_START_CLOSE``), or as often as it may be (``_CHAIN_MOST``): one of
    several kinds, as when the unit after another is put in, may change within
    far less than all of it is spread over."""
    while time.top / time.step < _CHAIN_MOST:
        points = np.arange(0.0, time.top + 0.25 * time.step, 0.5 * time.step)
        if _as_well_read(time.sf(points)):
            break
        time = time._replace(step=0.5 * time.step)
    return time


class ChainDips:
    """The preventive maintenance of a unit under age replacement whose
    units, one after another, each reach their replacement age ``age``
    (each with probability ``survive``): the ``n``-th after the first is
    maintained from ``(n + 1) age + T_n``, ``T_n`` the sum of ``n``
    maintenance times, for one more. Those times are nearly fixed, however
    long the unit runs, so the grid cannot hold them.

    The unit is down in the ``n``-th such maintenance with the probability
    that it happens, ``survive ** (n + 1)``, times that of ``T_n <= s < T_(n +
    1)``, ``s`` the time since ``(n + 1) age``. So the distributions of the
    sums ``T_n``, for ``n = 1..count + 1``, give it, its integral and its rate
    of change, and when each maintenance starts, all by one reading. A
    maintenance of a fixed time ``d`` is under way on ``[n d, (n + 1) d)``,
    exactly.

    With ``until_live`` (``_dead_on_arrival.UntilLive``) a unit put in may be
    dead on arrival, and the unit is down after each maintenance until a live
    one is in: the sums are of those times too. If the first unit is itself
    put in ``as_new``, at 0 or as the down time it starts in is over
    (``start``: its survival function and quantiles), its own maintenance
    comes as much later, and is the first of these (``first``).
    ``maintenance`` and ``dead`` are the two kinds of down periods, and
    ``put_in`` when each live unit is put in, where some are dead
    (``Spans``).

    The sums are followed on fine grids of their own, from the least each can
    be (``_Passing``: with ``_CHAIN_STEPS`` steps per standard deviation of
    the time, to about 1e-8 of a probability). A maintenance starts at once,
    and may end as soon, so the curve bends at a due time and soon after it as
    fast as the time's own distribution does there. The sums are therefore
    worked out again on finer grids from where they start (``_CHAIN_RATIO``),
    as a unit's curve is from when it can first fail (``unit_curve``), and
    each is read on the finest that reaches the time asked for. A sum of more
    than ``_CHAIN_POINTS`` cells moves to a grid of twice the step, once that
    tells it as well (``_as_well_read``): as its spread grows.

    ``within``, if given, is the last time after its due time at which any of
    these is asked for.

    ``chances``, if given, are those of the ``n``-th maintenance from the start
    on, of one unit that goes through them all (it is restored by each: see
    ``_partial_maintenance``). Only the one put in at the start may then be
    dead on arrival."""

    def __init__(
        self,
        age: float,
        survive: float,
        sf,
        splits,
        count: int,
        first_due: Optional[float] = None,
        first_survive: Optional[float] = None,
        within: float = np.inf,
        until_live: Any = None,
        as_new: bool = False,
        start: Optional[Tuple[Callable, Any]] = None,
        chances: Optional[np.ndarray] = None,
    ):
        self._chances = chances
        self.age = float(age)
        self.survive = float(survive)
        self._time = sf, splits
        # The first unit's maintenance (a unit not new at 0: sooner, and
        # with its own probability); the later ones follow at ``age``.
        self.first_due = self.age if first_due is None else float(first_due)
        self.first_survive = (
            self.survive if first_survive is None else float(first_survive)
        )
        self.count = int(count)
        self._within = float(within)
        dead = until_live is not None
        if dead and until_live.time is None:
            until_live = None  # one is in at once
        if chances is not None and until_live and until_live.fixed is None:
            start, until_live = until_live.time, None
        self._until_live = until_live
        #: The times that it sums, each its survival function and quantiles.
        self.times = [
            time
            for time in (self._time, start, until_live and until_live.time)
            if time and time[0] is not None
        ]
        self._repair = 0.0
        if until_live is not None and until_live.fixed is not None:
            self._repair = until_live.fixed
        self._as_new = int(as_new)
        #: Whether the first unit's maintenance is one of these.
        self.first = as_new and not (
            chances is None and start is None and until_live is None
        )
        # Each time's least, and what varies of it past that: a maintenance's,
        # what is left of the first down time, and until a live unit is in.
        self.least, self._lasts = _lasting(sf, splits, self._within)
        begun, left = start or (None, ())
        self._begin, self._start = _lasting(begun, left, self._within)
        if self._start is not None:
            self._start = _followed(self._start)
        self._dead: Optional[_Lasting] = None
        if until_live is not None and until_live.fixed is None:
            self._dead = _Lasting(
                until_live.sf,
                until_live.splits,
                float(until_live.splits.max()),
                until_live.width / _DEAD_STEPS,
            )
        self._kept = 0
        self._sums: List[_Sum] = [_Sum(0.0)]
        if self._lasts or self._start or self._dead:
            self._follow()
        numbers = range(self.count + 1)
        self.maintenance = Spans(
            [self.maintained(n) for n in numbers if n > 0 or self.first]
        )
        # (The unit put in at 0, or as what is left of a down time then is
        # over, comes after none: -1.)
        put_in = range(-self._as_new, self.count + 1)
        if chances is not None:
            put_in = range(-1, 0)
        waits = [self.dead_after(n) for n in put_in]
        self.dead = Spans([span for span in waits if span is not None])
        #: When each live unit is put in, of those that may be dead.
        self.put_in = Spans(
            [self.put_in_after(n) for n in put_in] if dead else []
        )

    @property
    def fixed(self) -> Optional[float]:
        """The time a maintenance takes, if it is always the same."""
        return self.least if self._lasts is None else None

    def _place(self, maintained: int, put_in: int) -> int:
        """Which of ``_sums`` is of so many maintenance times, and times until
        a live unit is in: one of each in turn, of those that vary."""
        lasts, dead = self._lasts is not None, self._dead is not None
        return maintained * lasts + put_in * dead

    def _turn(self, k: int) -> _Lasting:
        """The time that the sum after the ``k``-th has more."""
        varying = [t for t in (self._lasts, self._dead) if t is not None]
        return varying[(k + self._as_new) % 2 if len(varying) == 2 else 0]

    def _follow(self) -> None:
        """Work out ``_sums``, but for the least each can be: on a grid, and
        again on finer ones from there."""
        varying = [
            time
            for time in (self._lasts, self._start, self._dead)
            if time is not None
        ]
        # (One that may be over far sooner than others, or than it is asked
        # for, is followed on the finer grids until then.)
        across = min(max(time.top for time in varying), self._within)
        step = max(min(time.step for time in varying), across / _CHAIN_MOST)
        if self._start is not None:
            # (What is left of a down time may bend as it ends.)
            step = on_grid(step, self._start.top)
        last = self._place(self.count + 1, self.count + 1 + self._as_new)
        starts = self._begin_to_end(last, step)
        grids: list = [([], []) for _ in range(last + 1)]
        for level in range(_CHAIN_GRIDS + 1):
            sums = self._distributions(step, early=level > 0)
            for kept, of_step in zip(grids, sums):
                for finer, each in zip(kept, of_step):
                    finer[:0] = each
            near = np.array([0.0, _CHAIN_FIRST * step])
            ends = [time.sf(near) for time in varying]
            if max(float(at[0] - at[1]) for at in ends) <= _CHAIN_SOON:
                break
            step /= _CHAIN_RATIO
        self._sums = [
            _Sum.on(own, starts[k])._replace(
                before=_Sum.on(before, starts[k - 1]) if before else None
            )
            for k, (own, before) in enumerate(grids)
        ]

    def _begin_to_end(self, last: int, step: float) -> List[float]:
        """The rate at which each of ``_sums``, up to the ``last``, begins to
        be over, past the least it can be: by how the times that it sums do,
        told by so many of a ``step``."""
        known: Dict[int, _Time] = {}

        def begins(time: _Lasting, least: float) -> _Time:
            if id(time) not in known:
                known[id(time)] = _begins(time, least, step)
            return known[id(time)]

        summed = _Time(1.0, 0.0, 1.0)
        if self._start is not None:
            summed = summed.then(begins(self._start, self._begin))
        starts = [summed.starts / step]
        for k in range(last):
            time = self._turn(k)
            least = self.least if time is self._lasts else 0.0
            summed = summed.then(begins(time, least))
            starts.append(summed.starts / step)
        return starts

    def _distributions(self, step: float, early: bool):
        """Each of ``_sums`` in turn (as ``_Sum.on`` takes it), on a grid of
        ``step`` from the least it can be, and the sum before it on the same
        grid: all of it (but what is past ``within``); or, ``early``, its
        first ``_EARLY_STEPS`` steps alone, for the sums that may end in
        them."""

        def reach() -> int:
            """The cells to follow: those asked for, and two more for the
            reading of the last."""
            steps = _EARLY_STEPS if early else np.ceil(self._within / step)
            return int(min(steps + 2.0, 2.0**62))

        known: Dict[int, _Passing] = {}

        def passing(time: _Lasting) -> _Passing:
            if id(time) not in known:
                whole = max(math.ceil(time.top / step - 1e-9), 1)
                cells = min(whole, reach())
                self._keep(cells)
                known[id(time)] = _Passing(
                    time.sf, time.splits, step, cells, cells == whole
                )
            return known[id(time)]

        until = step * _EARLY_STEPS if early else np.inf
        # ``none`` is the chance that the sum is its least, and it may bend
        # ``bend`` steps from there: where the start is over, if it may be
        # that and no more.
        none, first, coming = 1.0, 0, np.zeros((2, 0))
        bend = 0
        if self._start is not None:
            none, coming = (
                passing(self._start).none,
                passing(self._start).first,
            )
            bend = round(self._start.top / step)

        def fine(none: float, first: int, coming: np.ndarray, bend, cut):
            """A sum that is its least with the chance ``none``, and the
            masses ``coming`` from the ``first`` cell on (``cut`` short, by
            what is past the grid): apart, up to where it may bend and on."""
            by = none + np.append(0.0, np.cumsum(coming[0]))
            left = np.append(np.cumsum(coming[0][::-1])[::-1], 0.0)
            if cut:
                left += 1.0 - math.fsum([none, *coming[0].tolist()])
            self._keep(2 * len(by))
            grids, begin, stop = [], 0, len(by) - 1
            for end in (bend - first, stop):
                if begin < end <= stop:
                    here = slice(begin, end + 1)
                    grid = partial(_Fine, (first + begin) * step, step)
                    upto = until if end == stop else (first + end) * step
                    grids.append((grid(by[here]), grid(left[here]), upto))
                    begin = end
            return grids

        last = self._place(self.count + 1, self.count + 1 + self._as_new)
        before: list = []
        # (Once some of a sum is past the grid, some of every later one is:
        # also of one in wider cells, which may end short of its reach.)
        cut = False
        for k in range(last + 1):
            cut = cut or first + coming.shape[1] >= reach()
            if none == 1.0:
                yield [], []
            else:
                if early and none + float(np.sum(coming[0])) < _NEVER:
                    return
                own = fine(none, first, coming, bend, cut)
                yield own, before
                before = own
            if k == last:
                return
            alone, start, old, bent, was = none, first, coming, bend, cut
            # The next sum is a time more.
            time = passing(self._turn(k))
            if not time.none:
                bend = 0
            after = none * time.first
            if coming.size:
                later = time.leaving(coming)
                later[:, : after.shape[1]] += after
                after = later
            none = none * time.none if none * time.none >= _NEVER else 0.0
            coming = after[:, : max(reach() - first, 1)]
            cut = cut or first + coming.shape[1] >= reach()
            if early:
                continue
            there = np.flatnonzero(np.abs(coming[0]) >= _NEVER)
            if there.size:
                begin = 0 if none else int(there[0])
                coming = coming[:, begin : there[-1] + 1]  # noqa: E203
                first += begin
            if coming.shape[1] > _CHAIN_POINTS and _as_well_read(
                np.cumsum(coming[0, first % 2 :])  # noqa: E203
            ):
                coming, first = self._wider(coming, first)
                step *= 2.0
                known.clear()
                bend, bent = (0 if at % 2 else at // 2 for at in (bend, bent))
                if before:
                    old, start = self._wider(old, start)
                    before = fine(alone, start, old, bent, was)

    def _keep(self, values: int) -> None:
        """Count what is kept, up to ``_CHAIN_VALUES``."""
        self._kept += values
        if self._kept > _CHAIN_VALUES:
            raise NotImplementedError(
                "its later age replacements, which fall at nearly fixed "
                "times, are too many, or their times too spread out, to "
                "follow exactly"
            )

    @staticmethod
    def _wider(coming: np.ndarray, first: int) -> Tuple[np.ndarray, int]:
        """The masses and slopes ``coming`` in the cells from the ``first``
        on, in cells twice as wide: each with its two cells' mass and
        mean."""
        before = first % 2
        after = (coming.shape[1] + before) % 2
        coming = np.pad(coming, ((0, 0), (before, after)))
        (mass, slope), (mass2, slope2) = coming[:, 0::2], coming[:, 1::2]
        wide = [mass + mass2, 1.5 * (mass2 - mass) + 0.5 * (slope + slope2)]
        return np.array(wide), first // 2

    def after(self, start: tuple, within: float) -> "ChainDips":
        """That of a unit put in as the time ``start`` is over (its survival
        function and quantiles), and of the one after it."""
        time = self.age, self.survive, *self._time
        return ChainDips(*time, 0, within=within, as_new=True, start=start)

    @property
    def takes(self) -> Tuple[float, float]:
        """The least and the most time that a maintenance takes."""
        more = 0.0 if self._lasts is None else self._lasts.top
        return self.least, self.least + more

    def due(self, n: int) -> Tuple[float, float]:
        """When the ``n``-th maintenance after the first is due, before the
        ``n`` maintenance times, and the probability that it happens. (That
        before the first, -1, is the start.)"""
        if n < 0:
            return 0.0, 1.0
        due = float(chain_due(self.first_due, self.age, n))
        if self._chances is not None:
            return due, float(self._chances[n])
        return due, self.first_survive * self.survive**n

    def _live_by(self, n: int) -> int:
        """How many live units have been put in by the ``n``-th maintenance
        after the first."""
        return 1 if self._chances is not None else n + self._as_new

    def sum_of(self, maintained: int, put_in: int) -> _Sum:
        """What so many maintenance times, and times until a live unit is
        in, come to together (and what was left of the first down time); but
        for repairs of a fixed time (``_repairs``)."""
        times = self._sums[self._place(maintained, put_in)]
        return times._replace(least=self._begin + maintained * self.least)

    def _repairs(self, put_in: int) -> Tuple[np.ndarray, np.ndarray]:
        """How many units dead on arrival there may have been as so many live
        ones were put in, and with what chances, where their repair time is
        fixed, so that the sums do not have it (else none)."""
        if self._until_live is None or self._dead is not None:
            return np.zeros(1), np.ones(1)
        return self._until_live.repairs(put_in)

    def maintained(self, n: int) -> Span:
        """The ``n``-th maintenance after the first."""
        put_in = self._live_by(n)
        begins, ends = self.sum_of(n, put_in), self.sum_of(n + 1, put_in)
        repairs, chances = self._repairs(put_in)
        later = repairs * self._repair
        return Span(*self.due(n), begins, ends, later, later, chances)

    def put_in_after(self, n: int) -> Span:
        """When the unit put in after it (live) is: it begins then."""
        put_in = self._live_by(n + 1)
        live = self.sum_of(n + 1, put_in)
        repairs, chances = self._repairs(put_in)
        later = repairs * self._repair
        return Span(*self.due(n), live, live, later, later, chances)

    def dead_after(self, n: int) -> Optional[Span]:
        """From the end of that maintenance until a live unit is in."""
        due, chance = self.due(n)
        if self._until_live is None:
            if self._chances is None or self._start is None:
                return None
            # (All that it starts in: until a live one is in.)
            none = np.zeros(1)
            own = _Sum(0.0), self.sum_of(0, 0), none, none, np.ones(1)
            return Span(due, chance, *own)
        put_in = n + 1 + self._as_new
        begins = self.sum_of(n + 1, put_in - 1)
        repairs, chances = self._repairs(put_in)
        if self._dead is not None:
            live, none = self.sum_of(n + 1, put_in), repairs
            return Span(due, chance, begins, live, none, none, chances)
        # Of a fixed repair time: in the one after each of the times at which
        # a unit is put in, if that is dead.
        later, until = repairs * self._repair, (repairs + 1.0) * self._repair
        numbers = self._until_live.odds * chances
        return Span(due, chance, begins, begins, later, until, numbers)


class FailureIntensity:
    """How fast a unit fails at each time, but for its failures at exact
    times, which have no rate; at a time a unit is put into service or
    maintained at exactly, just after it.

    A unit put into service at an exact time (the first, at 0, or one after
    a repair or a maintenance of a fixed time) fails at its life's density
    from then on, which a grid would spread over a step either side.
    ``sure`` lists those units, ``(times, numbers, density, until)`` for
    each life, maintained at the age ``until``. The others fail at the rate
    ``others`` at each of the grid's points, on a line between them. At the
    times ``bends``, at which the rate they are put in at can jump, the line
    either side is that through the two points beyond; and until each of
    ``starts``, when one of them put in at 0 that is not dead on arrival can
    first fail, and when the first is maintained and the next may be dead on
    arrival, that through the two points before those either side of it, which
    have some of what fails after it (but within the first ``_CELLS``, where
    it is no such line, and the few that fail at first may round to none). A
    failure repaired in a fixed time may put in a unit dead on arrival, which
    fails then: ``echoes`` gives the times after a failure at which such
    failures follow, and how many of them, the failure itself first.
    ``but_for`` the units on schedule, whose failures are followed by
    themselves, are left out (see ``_on_schedule``). ``back`` is how fast
    those dead on arrival fail that are put in as a down time at 0 is over
    (see ``_dead_as_back``)."""

    def __init__(
        self,
        step: float,
        others: np.ndarray,
        bends: np.ndarray,
        sure: list,
        echoes: Tuple[np.ndarray, np.ndarray],
        but_for: bool = False,
        starts: Sequence[float] = (),
        back: Optional[Callable] = None,
    ):
        self.but_for = but_for
        self.back = back
        self.step = step
        self.starts = starts
        self.sure = sure
        self.echoes = echoes
        self.others = others
        bends = bends[(bends > 0.0) & (bends < step * (len(others) - 1))]
        at = np.unique(np.rint(bends / step).astype(int))
        #: The points from which on, and up to which, it is read on the line
        #: through the two beyond.
        self.ahead, self.behind = np.zeros((2, len(others)), dtype=bool)
        self.ahead[at[(at > 0) & (at < len(others) - 2)]] = True
        self.behind[at[at > 1]] = True

    def __call__(self, x: np.ndarray) -> np.ndarray:
        rate = np.zeros(len(x))
        for later, number in zip(*self.echoes):
            on = np.flatnonzero(self._past(x) >= later)
            rate[on] += number * self._at(np.maximum(x[on] - later, 0.0))
        return rate

    @staticmethod
    def _past(x: np.ndarray) -> np.ndarray:
        """``x``, to compare with an exact time: past it at it, however
        either is rounded."""
        return x * (1.0 + 1e-12)

    def line(self, x: np.ndarray, value: Callable) -> np.ndarray:
        """A rate at each ``x`` that has the ``value(k)`` at each of the
        grid's points, by their numbers."""
        k = np.clip((x / self.step).astype(int), 0, len(self.others) - 2)
        u = x / self.step - k
        start, end = value(k), value(k + 1)
        after = np.where(self.ahead[k], 2.0 * end - value(k + 2), start)
        before = np.where(self.behind[k + 1], 2.0 * start - value(k - 1), end)
        rate = (1.0 - u) * after + u * before
        for start in self.starts:
            last = int(start / self.step) - 1
            near = (k >= last) & (x < start)
            if last > _CELLS and near.any():
                low, high = (value(np.array([i])) for i in (last - 1, last))
                rate[near] = high + (x[near] / self.step - last) * (high - low)
        return rate

    def _at(self, x: np.ndarray) -> np.ndarray:
        """The rate at each ``x`` but for those dead on arrival after a
        repair of a fixed time."""
        last = len(self.others) - 1
        others = self.line(x, lambda k: self.others[np.clip(k, 0, last)])
        rate = np.maximum(others, 0.0)
        if self.back is not None:
            rate += self.back(x)
        past = self._past(x)
        for times, numbers, density, until in self.sure:
            oldest = np.searchsorted(times + until, past, side="right")
            newest = np.searchsorted(times, past, side="right")
            for j in range(int((newest - oldest).max(initial=0))):
                on = np.flatnonzero(oldest + j < newest)
                unit = oldest[on] + j
                age = np.maximum(x[on] - times[unit], 0.0)
                rate[on] += numbers[unit] * density(age)
        return rate


class _Units(NamedTuple):
    """The units of one life put into service, for ``_failure_intensity``:
    the CDF ``cdf`` of their failures before they are maintained, its
    quantiles ``splits``, its lattice ``fails`` and its atom at 0, ``dead``;
    their life's density ``pdf``; and the age ``due`` they are maintained
    at, which they reach with probability ``reach``."""

    cdf: Callable
    splits: Any
    fails: np.ndarray
    dead: float
    pdf: Optional[Callable]
    due: float
    reach: float


def _failure_intensity(
    t: np.ndarray,
    first: Optional[_Units],
    new: bool,
    delays: list,
    lives: list,
    starts: list,
    repair: Tuple[Callable, Any],
    maintaining: list,
    switch: Optional[float],
    after: Optional[np.ndarray],
    late: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> FailureIntensity:
    """How fast a unit fails (see ``FailureIntensity``), on the grid ``t``.

    ``first`` is the unit up at 0 (``new`` then, with those put in at that
    instant after it), and one is put in after the times ``delays`` instead,
    one after another, if any takes some time: each a time's survival function
    and quantiles, as that of a ``repair`` is, and those that a maintenance
    takes, ``maintaining``. ``lives`` are the units put in after it, those put
    in from the time ``switch`` on being the second, and ``starts`` when each
    is put in, on the grid. ``after``, where those on schedule are followed by
    themselves, is when those put in after a failure are (see
    ``FailureIntensity``: but of a life that may end at exact times, that has
    them all). ``late`` are failures of the first unit that are not, on the
    grid, and when they start to come."""
    step, end, size = t[1], float(t[-1]), len(t)
    convolve = _Spectra(size).convolve

    def exactly(times: list) -> list:
        """The exact times at which these, one after another, may be over:
        ``(time, probability)`` for each."""
        out = [(0.0, 1.0)]
        for sf, splits in times:
            ends = _exact_times(_ended(sf), splits, end)
            out = [
                (u + v, p * q)
                for u, p in out
                for v, q in ends
                if p * q > _NEVER and u + v <= end
            ]
        return out

    but_for = after is not None
    but_for = but_for and not _atoms(lives[0].cdf, lives[0].splits, end)
    if but_for:
        delays, starts = [], [after]
        lives = [lives[0]._replace(reach=0.0)]
        first = first and first._replace(reach=0.0)
    repaired, kept = exactly([repair]), exactly(maintaining)

    def following(units: _Units) -> list:
        """How long after one of these is put in its next is, where that is
        an exact time: ``(time, probability)`` for each."""
        failing = _exact_times(units.cdf, units.splits, end)
        ways = ((failing, repaired), ([(units.due, units.reach)], kept))
        return [
            (u + v, p * q)
            for before, after in ways
            for u, p in before
            for v, q in after
            if p * q > 0.0
        ]

    def lattice(ends: list) -> np.ndarray:
        """The same on the grid."""
        out = np.zeros(size)
        for time, q in ends:
            out += _atom_lattice(q, time, t)
        return out

    def follow(units: _Units, times, numbers) -> None:
        """Follow the ``units`` put in at exact times by themselves."""
        density = _spread_density(units.cdf, units.pdf, units.splits, end)
        sure.append((times, numbers, density, units.due))

    sure: list = []
    after_first = [e for e in exactly(delays) if delays and e[0] > 0.0]
    if first is not None:
        follow(first, np.zeros(1), np.ones(1))
        after_first += [e for e in following(first) if not new or e[0] > 0.0]
    others = starts
    exact = [np.zeros(size) for _ in lives]
    if after_first:
        nexts = [following(units) for units in lives]

        def life(time: float) -> int:
            return int(switch is not None and time >= switch * (1.0 - 1e-12))

        times, numbers = _exact_starts(
            after_first, lambda time: nexts[life(time)], end
        )
        of = np.array([life(time) for time in times])
        for k, units in enumerate(lives):
            follow(units, times[of == k], numbers[of == k])
        # The others: the grid's less these, as it has them.
        cycles = [lattice(ends) for ends in nexts]
        one_minus = -cycles[0]
        one_minus[0] += 1.0
        cycle1 = lattice(after_first)
        later = convolve(cycle1, _series_inverse(one_minus, size))
        exact = [later]
        if switch is not None:
            before = np.where(t < switch * (1.0 - 1e-12), 1.0, 0.0)
            old, new_design = cycles
            exact = [
                *_switched(
                    t,
                    switch,
                    later,
                    cycle1,
                    old,
                    new_design,
                    convolve,
                    share=before,
                )
            ]
        others = [every - sure for every, sure in zip(starts, exact)]
    failures, dead = np.zeros(size), 0.0
    for put_in, units in zip(others, lives):
        failures = failures + convolve(put_in, units.fails)
        dead += units.dead * put_in[0]
    if late is not None:
        failures = failures + late[0]
    back: Optional[Callable] = None
    if first is None and len(delays) == 1:
        down, splits = delays[0]
        back, theirs = _dead_as_back(
            down,
            splits,
            [units.dead for units in lives],
            sum(q for v, q in repaired if v == 0.0),
            switch,
            t,
        )
    echoes = (np.zeros(1), np.ones(1))
    fixed = [(v, q) for v, q in repaired if q > 0.0]
    if len(lives) == 1 and lives[0].dead > 0.0 and fixed:
        # Those dead on arrival after a repair of an exact time fail that
        # long after the failure repaired: every failure but those at exact
        # times, which the units put in at exact times have.
        share = lives[0].dead
        spread = failures + convolve(exact[0], lives[0].fails)
        spread -= share * exact[0]
        if first is not None:
            spread += first.fails
            spread[0] -= first.dead
        echo = share * convolve(spread, lattice(fixed))
        failures, dead = failures - echo, dead - echo[0]
        dies = [(v, share * q) for v, q in fixed]
        echoes = _exact_starts([(0.0, 1.0)], lambda _: dies, end)
    if back is not None:
        failures, dead = failures - theirs, dead - theirs[0]
    # The others' at each grid point are those of its hat, a step. At 0 none
    # has had time to fail but one dead on arrival, among those put in over
    # half a step.
    rate = failures[:-1] / step
    rate[0] = 2.0 * dead / step
    lasting = [v for v, _ in fixed]
    bends = [np.empty(0) if late is None else late[1]]
    # (Or at a rate from the least that it can be on.)
    least = _suddenly_from(*repair) if lives[0].dead > 0.0 else None
    lasting += [least] if least else []
    for times, _, _, until in sure:
        ends = np.add.outer(times, [0.0, until])
        bends.append(np.add.outer(ends, lasting).ravel())
    begins = []
    if lives[0].dead > 0.0:
        # When the first may be maintained, and one put in at 0 first fail
        # (but one dead on arrival).
        begins.append(lives[0].due if first is None else first.due)
        if others[0][0] > 0.0:
            failed, splits = lives[0].cdf, lives[0].splits
            share = lives[0].dead
            begins.append(_guaranteed(lambda x: failed(x) - share, splits, t))
    return FailureIntensity(
        step,
        rate,
        np.concatenate(bends),
        sure,
        echoes,
        but_for,
        [time for time in begins if time <= end],
        back,
    )


def _dead_as_back(
    down: Callable,
    splits,
    dead: List[float],
    at_once: float,
    switch: Optional[float],
    t: np.ndarray,
) -> Tuple[Callable, np.ndarray]:
    """The units put in as a down time at 0 is over (its survival function
    ``down`` and quantiles ``splits``) that fail then, dead on arrival: how
    fast they do at each time, however suddenly that time may be over, but for
    those at exact times; and how many of them the grid ``t`` has at each of
    its points. A share ``dead`` of each life's are, those put in from the
    time ``switch`` on being of the second; and so many (``at_once``) of their
    repairs take no time."""
    ended = _ended(down)
    jumps = _atoms(ended, splits, float(t[-1]))
    _, mass, position = _cells(_without(ended, jumps), t, splits)
    if jumps:
        density = _spread_density(ended, None, splits, float(t[-1]))
    else:
        density = partial(_density, down, splits=splits)
    before = np.ones(len(t))
    if switch is not None:
        before = _hat_before(t, switch)
    first, *others = [each / (1.0 - each * at_once) for each in dead]
    then = others[0] if others else first

    def back(x: np.ndarray) -> np.ndarray:
        late = switch is not None and x >= switch
        return density(x) * np.where(late, then, first)

    theirs = first * before + then * (1.0 - before)
    return back, theirs * _lattice(0.0, mass, position)


class _Arrivals(NamedTuple):
    """How those dead on arrival are counted, where the live units alone are
    followed (see ``_dead_on_arrival``): ``odds`` of them for each live one
    put in, which are those that have failed or been maintained, and one that
    is up (it is down with the chance ``down(x)``, and is up at the rate
    ``rising(x)`` more), but for one up at 0 already (``first`` is 0 then,
    else 1). ``at_0`` is the chance that the unit new at 0 is dead. Before
    ``until``, when the first is maintained, and ``sure()``, when a live one
    can first fail (never, for one that may at any time), they fail as fast as
    the curve of the unit as it is has it (``given()``)."""

    odds: float
    at_0: float
    first: float
    down: Callable
    rising: Callable
    given: Callable
    until: float
    sure: Callable[[], float]


class UnitEvents:
    """What a unit new at 0 is expected to do by each time (see
    ``unit_curve``), on the grid ``times``.

    Its first unit fails at a time with CDF ``fail_cdf`` (none after its
    replacement age), with ``first_atoms``, ``(time, probability)``, at
    exact times (``again`` of those at 0 are of units put in after one dead
    on arrival, repaired in no time); a failure's repair takes time with
    probability
    ``repair_drop``. ``later`` is the later units' expected failures before
    each grid point, ``lattice`` how many of them come at each (see
    ``_running``), and ``first_later`` those before each time in the first
    cell, so that a tiny count keeps its digits. ``intensity()`` works out
    how fast the unit fails (see ``FailureIntensity``).

    Under age replacement the units that each reach their age, one after
    another, are maintained as ``chain`` has it (``ChainDips``), and the first
    at ``first_maintenance``, its time and chance, if that is known and not
    one of the chain's. ``others`` is the other units' expected maintenance at
    each grid point, a lattice (see ``_running``), but for the maintenance,
    and the failures, that ``schedule`` has (see ``_on_schedule.OnSchedule``).
    A maintenance takes time with probability ``maintenance_drop`` (None: it
    does not take the unit down). ``arrivals`` counts those dead on arrival,
    where the rest of this is of the live ones alone. Past the grid's end,
    the counts grow at ``failure_rate`` and ``preventive_rate``, the long-run
    rates, which the caller sets when the grid has settled."""

    def __init__(
        self,
        times: np.ndarray,
        fail_cdf: Callable,
        first_atoms: list,
        repair_drop: float,
        later: np.ndarray,
        lattice: np.ndarray,
        first_later: Callable,
        intensity: Callable,
        others: Optional[np.ndarray] = None,
        chain: Optional[ChainDips] = None,
        schedule: Any = None,
        maintenance_drop: Optional[float] = None,
        first_maintenance: Optional[Tuple[float, float]] = None,
        again: float = 0.0,
        arrivals: Optional[_Arrivals] = None,
    ):
        self.times = times
        self.fail_cdf = fail_cdf
        self.first_atoms = list(first_atoms)
        self.repair_drop = repair_drop
        self.later = later
        self.lattice = lattice
        self.later_bends = _bends(later, lattice)
        self.first_later = first_later
        self._intensity = intensity
        self.others = self.others_bends = None
        self.others_lattice = others
        if others is not None:
            self.others = _running(others)
            self.others_bends = _bends(self.others, others)
        self.chain = chain
        self.schedule = schedule
        self.maintenance_drop = maintenance_drop
        self.first_maintenance = first_maintenance
        self.again = again
        self.arrivals = arrivals
        #: Whether each maintenance puts in a new unit.
        self.renewing = True
        #: Those that do, of a unit that the rest restore only partly
        #: (``_partial_maintenance.Replacing``).
        self.replacing: Any = None
        self.failure_rate: Optional[float] = None
        self.preventive_rate: Optional[float] = None
        #: What to add to them just after the times at which many units start
        #: to fail again together (``_moments.Moments``).
        self.soon: Any = None
        #: And soon after 0 (``_first_cells.FirstCells``).
        self.first_cells: Any = None
        #: Whether what is counted as maintenance is of units that fail then
        #: (see ``_failing_at_age``).
        self.all_failures = False

    def _maintained(self, x: np.ndarray) -> np.ndarray:
        """The expected preventive maintenance before each ``x`` on the
        grid (none, without age replacement)."""
        if self.others is None or self.others_bends is None:
            return np.zeros(len(x))
        inside = np.minimum(x, self.times[-1])
        out = _read(self.times, self.others, self.others_bends, inside)
        if self.soon is not None:
            out += self.soon.maintained(
                inside, self.others, self.others_lattice
            )
        if self.chain is not None:
            # (None that is put in after 0 comes to its age sooner.)
            out[x <= self.chain.age] = 0.0
        if self.first_maintenance is not None:
            due, chance = self.first_maintenance
            out += chance * (x > due)
        if self.chain is not None:
            out += self.chain.maintenance.before(x)
        if self.schedule is not None:
            out += self.schedule.counted().begun.before(x)
        return out

    def _maintaining(self, x: np.ndarray) -> np.ndarray:
        """How fast that grows at each ``x`` on the grid, but at exact
        times."""
        if self.others_lattice is None:
            return np.zeros(len(x))
        rate = self.others_lattice / self.times[1]
        out = np.interp(x, self.times, rate)
        if self.chain is not None:
            out += self.chain.maintenance.beginning(x)
        if self.schedule is not None:
            out += self.schedule.counted().begun.rate(x)
        if self.soon is not None:
            out += self.soon.maintaining(x)
        return out

    def _dead(self, x: np.ndarray, others: np.ndarray) -> np.ndarray:
        """The expected failures of units dead on arrival before each ``x``
        on the grid, ``others`` being those of the live ones and the
        maintenance (none, where those are counted with the rest)."""
        dead = self.arrivals
        if dead is None:
            return np.zeros(len(x))
        up = dead.first - dead.down(np.nextafter(x, 0.0))
        return dead.odds * (others + up)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The expected failures, planned outages, corrective and
        preventive actions before each ``x`` (see ``GridCurve.events``)."""
        x = np.asarray(x, dtype=float)
        end = float(self.times[-1])
        inside = np.minimum(x, end)
        # (What begins at the grid's end exactly has begun by any later time.)
        begun = np.minimum(x, np.nextafter(end, np.inf))
        # The first unit: its life's continuous part to ``inside``, and its
        # atoms strictly before ``x``.
        first = np.array(self.fail_cdf(inside), dtype=float)
        for at, probability in self.first_atoms:
            first -= probability * (inside >= at)
            first += probability * (x > at)
        later = _read(self.times, self.later, self.later_bends, inside)
        early = inside < self.times[1]
        later[early] = self.first_later(inside[early])
        failures = first + later
        if self.first_cells is not None:
            failures += self.first_cells.failed(inside)
        if self.soon is not None:
            failures += self.soon.failed(inside, self.later, self.lattice)
        if self.schedule is not None:
            failures += self.schedule.counted().failures.before(begun)
        preventive = self._maintained(begun)
        put_in = failures + preventive if self.renewing else failures
        failures = failures + self._dead(begun, put_in)
        if self.all_failures:
            failures = failures + preventive
        past = np.maximum(x - end, 0.0)
        if self.failure_rate is not None:
            failures = failures + self.failure_rate * past
        # Nothing happens before 0 (the lattice's rounding aside).
        started = x > 0.0
        failures = np.where(started, failures, 0.0)
        if self.others is None or self.all_failures:
            return _events(failures)
        if self.preventive_rate is not None:
            preventive = preventive + self.preventive_rate * past
        preventive = np.where(started, preventive, 0.0)
        planned = None if self.maintenance_drop is None else preventive
        return _events(failures, planned, preventive=preventive)

    @cached_property
    def intensity(self) -> "FailureIntensity":
        """How fast the unit fails at each time on the grid."""
        return self._intensity()

    def rate(self, x: np.ndarray) -> np.ndarray:
        """The expected failures per unit of time at each ``x``, but for
        those at exact times (see ``FailureIntensity``)."""
        x = np.asarray(x, dtype=float)
        inside = np.minimum(x, self.times[-1])
        rate = np.empty(len(x))
        first = np.zeros(len(x), dtype=bool)
        if self.arrivals is not None:
            until = min(self.arrivals.until, self.arrivals.sure())
            if self.soon is not None:
                until = min(until, self.soon.begins)
            first = inside < until
            if first.any():
                rate[first] = self.arrivals.given().intensity(inside[first])
        if not first.all():
            rate[~first] = self._failing(inside[~first])
        if self.failure_rate is None:
            return rate
        return np.where(x > self.times[-1], self.failure_rate, rate)

    def _failing(self, x: np.ndarray) -> np.ndarray:
        """``rate`` at each ``x`` on the grid."""
        rate = self.intensity(x)
        if self.first_cells is not None:
            rate += self.first_cells.failing(x)
        if self.soon is not None:
            rate += self.soon.failing(x, self.intensity.line)
        if self.intensity.but_for:
            rate += self.schedule.counted().failures.rate(x)
        if self.arrivals is None and not self.all_failures:
            return rate
        maintained = self._maintaining(x)
        if self.arrivals is not None:
            # The dead ones are put in as the live ones are (see ``_dead``).
            put_in = rate + self.arrivals.rising(x)
            put_in += maintained * self.renewing
            rate += self.arrivals.odds * np.maximum(put_in, 0.0)
        return rate + maintained if self.all_failures else rate

    def atoms(self, stop: float) -> Atoms:
        """The unit's events at exact times before ``stop`` (see
        ``Atoms``): the first unit's failures, the maintenance that starts at
        a time known exactly, and those put in then that are dead on
        arrival."""
        zero = 0.0
        rows: list = []
        for at, chance in self.first_atoms:
            again = zero if at > 0.0 else self.again
            drop = chance * self.repair_drop
            rows.append((at, chance - again, zero, zero, drop, again))
        out = [np.array(rows, dtype=float).reshape(-1, 6).T]

        def add(*columns) -> None:
            out.append(np.array(np.broadcast_arrays(*columns), dtype=float))

        maintained: List[Tuple[Any, Any]] = (
            [] if self.first_maintenance is None else [self.first_maintenance]
        )
        if self.chain is not None:
            maintained.append(self.chain.maintenance.known())
        for times, chances in maintained:
            takes = self.maintenance_drop
            planned = zero if takes is None else chances
            drop = zero if takes is None else chances * takes
            kinds = zero, planned, chances
            if self.all_failures:
                kinds = chances, zero, zero
            add(np.atleast_1d(times), *kinds, drop, zero)
        if self.arrivals is not None and self.chain is not None:
            times, live = self.chain.put_in.known()
            at_0 = np.where(times > 0.0, zero, self.arrivals.at_0)
            dead = self.arrivals.odds * live - at_0
            add(times, at_0, zero, zero, at_0 * self.repair_drop, dead)
        merged = np.concatenate(out, axis=1)
        merged = merged[:, (merged[0] < stop) & (merged[0] <= self.times[-1])]
        return Atoms(*merged[:, np.argsort(merged[0], kind="stable")])

    def settled(self, tolerance: float = 1e-7) -> bool:
        """Whether the counts have reached their long-run rates over the
        last quarter of the grid, to ``tolerance`` relative to the rate
        (or, for a rate of 0, to the mean rate so far)."""
        n = len(self.times) - 1
        tail = self.times[n - n // 4 :]  # noqa: E203
        if len(tail) < 3:
            return False
        events = self.events(tail)
        for key, rate in (
            ("failures", self.failure_rate),
            ("preventive", self.preventive_rate),
        ):
            if key == "preventive" and self.others is None:
                continue
            if rate is None:
                return False
            slope = np.diff(events[key]) / np.diff(tail)
            scale = max(rate, float(events[key][-1]) / float(tail[-1]))
            if np.any(np.abs(slope - rate) > tolerance * scale):
                return False
        return True


class StageCurves:
    """Which stage a unit that degrades through stages is in, from new (see
    ``unit_curve``): ``first(x)``, the probability that the first unit is
    in each stage at ``x`` (one row per stage), and ``later``, that a later
    one is, at each grid point of ``times``. Past the grid's end the unit's
    up time is shared among the stages as ``fractions`` (set by the caller
    when the grid has settled): the long-run share of its up time in
    each."""

    def __init__(self, times: np.ndarray, first: Callable, later):
        self.times = times
        self.first = first
        self.later = later
        self.fractions: Optional[np.ndarray] = None

    def shares(self, x: np.ndarray) -> np.ndarray:
        """The share of the probability that the unit is up at each ``x``
        that falls in each stage (one row per stage)."""
        x = np.asarray(x, dtype=float)
        inside = np.minimum(x, self.times[-1])
        occupied = np.atleast_2d(np.asarray(self.first(inside), dtype=float))
        occupied = occupied + np.vstack(
            [np.interp(inside, self.times, row) for row in self.later]
        )
        total = occupied.sum(axis=0)
        shares = np.zeros_like(occupied)
        shares[0] = 1.0  # where it cannot be up: a new unit's first stage
        np.divide(occupied, total, out=shares, where=total > 0.0)
        if self.fractions is not None:
            shares[:, x > self.times[-1]] = self.fractions[:, None]
        return shares

    def settled(self, tolerance: float = 1e-8) -> bool:
        """Whether the shares have reached ``fractions`` over the last
        quarter of the grid."""
        if self.fractions is None:
            return False
        n = len(self.times) - 1
        tail = self.times[n - n // 4 :]  # noqa: E203
        shares = self.shares(tail)
        return bool(
            np.all(np.abs(shares - self.fractions[:, None]) <= tolerance)
        )


def failed_at(curve, x: np.ndarray) -> np.ndarray:
    """A node's probability of being down unplanned (in a repair, or
    failed unseen: see ``_unplanned``) at each time ``x``, from its curve:
    the curve's own ``failed_at`` where it has planned work it tells
    apart, else all its downtime."""
    x = np.asarray(x, dtype=float)
    own = getattr(curve, "failed_at", None)
    return curve.down_at(x) if own is None else own(x)


def settled_within(unavailability: float) -> float:
    """How close to its long-run ``unavailability`` a curve must be to be
    taken to have settled there, after which it holds that value: 1e-10, or
    1e-8 of an unavailability below 0.01, so that a small one is followed
    for as long as a large one is."""
    if unavailability > 0.0:
        return min(1e-10, 1e-8 * unavailability)
    return 1e-10


def curve_breaks(curve, start: float, stop: float) -> np.ndarray:
    """The times in ``[start, stop]`` at which ``curve`` may bend or jump
    other than on its grids (see ``curve_grids``): all its knots, for a
    curve that has none."""
    breaks = getattr(curve, "breaks", None)
    return curve.knots(start, stop) if breaks is None else breaks(start, stop)


def curve_jumps(curve, start: float, stop: float) -> np.ndarray:
    """The times in ``[start, stop]`` at which ``curve`` may jump: those it
    gives (its ``may_jump``), or any of its breaks but its grids' ends. Where
    it goes from one of its grids to the next, it moves by the grids' errors
    and does not jump."""
    may_jump = getattr(curve, "may_jump", None)
    if may_jump is not None:
        return may_jump(start, stop)
    ends = [grid.until for grid in curve_grids(curve)]
    breaks = curve_breaks(curve, start, stop)
    return breaks[~np.isin(breaks, ends)]


class Grid(NamedTuple):
    """A grid of times a curve is worked out on: its ``step``, and the
    times ``start`` to ``until`` between which the curve changes on it."""

    step: float
    until: float
    start: float = 0.0

    def later(self, time: float) -> "Grid":
        """The grid ``time`` later."""
        return Grid(self.step, self.until + time, self.start + time)


def curve_grids(curve) -> list:
    """The grids whose points alone ``curve`` bends at sharply between its
    breaks (see ``curve_breaks``): a ``Grid`` for each. None (an empty
    list), for a curve whose knots are all breaks."""
    grids = getattr(curve, "grids", None)
    return [] if grids is None else [Grid(*grid) for grid in grids()]


class GridCurve:
    """A unit's point availability on a grid from 0: one less its
    probability of being down, ``down`` at the grid's points and its dips.

    ``down`` is worked out as itself, so that a small one keeps its
    digits. Between the points it goes as its ``terms`` do (see ``_Term``
    and ``_grid_down``) and, in the cell it can first fail in, as
    ``first_failures``, the unit's expected failures by each time in it
    (but those of the dips).
    A dip is ``(probability, start, sf, splits)``: a down period that
    starts at ``start`` with that probability and lasts a time with
    survival function ``sf`` (quantiles ``splits``). ``followed`` are the
    parts of the probability that are followed by themselves (see
    ``ChainDips`` and ``_on_schedule.Following``), and ``bent`` a part of
    the terms that is too, as it bends between the grid's points: what is
    read on the grid is the rest (see ``Stopped``).

    After the grid's end it is down with probability ``long_run_down`` if
    given (it has settled there by then); otherwise the grid reaches the
    times it is needed at. ``unit_events``, if counted, are the unit's
    expected events (see ``UnitEvents``), and ``stages``, if followed, the
    stages of a unit that degrades (see ``StageCurves``).
    Nothing happens to the unit before ``start``: 0, or later for a life
    with an offset (``start_at``). ``early``, if given, is the same unit's
    curve from there on a finer grid, which is the curve up to that grid's
    end (see ``unit_curve``): every value there is the early grid's."""

    period = None

    def __init__(
        self,
        step: float,
        down: np.ndarray,
        terms: list,
        first_failures: Callable,
        dips=(),
        long_run_down: Optional[float] = None,
        followed=(),
        bent: Optional["Stopped"] = None,
    ):
        self.times = step * np.arange(len(down))
        self.down = down if bent is None else down - bent.at(self.times)
        #: The parts of ``down`` (see ``_grid_down``, ``_cell_downtime``).
        self.terms = list(terms)
        self.first_failures = first_failures
        #: The cell it can first fail in: the first, but for a life that
        #: starts later (an offset).
        failed = np.flatnonzero(first_failures(self.times) > 0.0)
        self._opens = max(int(failed[0]) - 1, 0) if failed.size else 0
        self._between: Optional[tuple] = None
        self._grid_cells: Optional[np.ndarray] = None
        self._grid_running: Optional[np.ndarray] = None
        self.dips = list(dips)
        #: The dip that is left out of it, if one is (``without_first_dip``).
        self.left_out: list = []
        self.long_run_down = long_run_down
        self.bent = bent
        self.followed = list(followed) + ([] if bent is None else [bent])
        #: What takes the place of its grid just after the times at which many
        #: units start to fail again together, its moments
        #: (``_moments.Followed``).
        self.moments: Any = None
        self.unit_events: Optional[UnitEvents] = None
        self.stages: Optional[StageCurves] = None
        #: What of the units on schedule is followed by itself: the
        #: ``ChainDips``, how many maintenances, the ``OnSchedule``, and the
        #: repairs in two (``_on_schedule.parted``).
        self.plan: Optional[tuple] = None
        #: What comes of the units put in before a time, if that is asked for
        #: (``_kept_in_service.Kept``).
        self.kept: Any = None
        #: How long it is until a live unit is in, if that is followed by
        #: itself (see ``_dead_on_arrival.UntilLive``).
        self.until_live: Any = None
        #: For a unit whose maintenance takes time: the curve of its
        #: probability of not being in a repair (see ``failed_at``).
        self.failed_curve: Optional["GridCurve"] = None
        #: The failure rate of every unit of it while it is up, if they
        #: all have the same constant one (see ``intensity``).
        self.constant: Optional[float] = None
        #: The curve on a finer grid, from ``start`` to its end.
        self.early: Optional["GridCurve"] = None
        self.start = 0.0

    @property
    def later(self) -> Later:
        """What it has worked out of the units put in after the first."""
        unit = None if self.plan is None else self.plan[2].unit
        return Later(unit, self.until_live)

    def follow_soon(self, soon: Any) -> None:
        """Follow the unit by ``soon`` (a ``_moments.Moments``) just after the
        times at which many units start to fail again together."""
        for curve, down in (self, soon.down), (
            self.failed_curve,
            soon.repairs,
        ):
            if curve is not None:
                curve.moments = down
                curve.followed.append(down)

    def put_right(self, first: Any) -> None:
        """Put its first cells right, by what its grid is off by there (a
        ``_first_cells.FirstCells``, or None where it is not)."""
        if first is None:
            return
        for curve in (self, self.failed_curve):
            if curve is not None:
                curve.followed.append(first)
        if self.unit_events is not None:
            self.unit_events.first_cells = first

    def start_at(self, start: float) -> None:
        """Nothing happens to the unit before ``start``."""
        self.start = start
        if self.failed_curve is not None:
            self.failed_curve.start = start

    def without_first_dip(self) -> "GridCurve":
        """It, and its early grids, without the first of their dips."""
        out = copy.copy(self)
        out.dips, out.left_out = self.dips[1:], self.dips[:1]
        if self.failed_curve is not None:
            out.failed_curve = self.failed_curve.without_first_dip()
        if self.early is not None:
            out.early = self.early.without_first_dip()
        return out

    def _early(
        self, x: np.ndarray, own: Callable, value: Callable, rate=False
    ):
        """The values at ``x`` (along the last axis): on this grid,
        ``own(x)``, but the early grid's where it is the curve,
        ``value(early, since)`` for the times since its start: up to its end,
        at which a ``rate`` is this grid's, that from then on."""
        if self.early is None:
            return own(x)
        since, end = x - self.start, self.early.times[-1]
        inside = (since >= 0.0) & (since < end if rate else since <= end)
        if not inside.any():
            return own(x)
        early = value(self.early, since[inside])
        out = np.empty((*early.shape[:-1], len(x)))
        out[..., inside] = early
        if not inside.all():
            out[..., ~inside] = own(x[~inside])
        return out

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being in a repair, after a failure, at each
        time ``x`` (down unplanned; the rest of its downtime is its
        maintenance, planned): worked out in its own right where its
        maintenance takes time, else all its downtime."""
        x = np.asarray(x, dtype=float)
        if self.failed_curve is None:
            return self.down_at(x)
        return self.failed_curve.down_at(x)

    def stages_at(self, x: np.ndarray) -> np.ndarray:
        """The probability that the unit is up and in each of its stages
        at each time ``x`` (one row per stage): its point availability
        shared among the stages (see ``StageCurves``), so that the rows add
        up to it."""
        assert self.stages is not None, "stages were not asked for"
        x = np.asarray(x, dtype=float)
        shares = self.stages.shares
        return self._early(
            x,
            lambda x: shares(x) * (1.0 - self._own_down(x)),
            lambda early, since: early.stages_at(since),
        )

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x`` (in
        ``[0, x)``, as the simulation counts them): ``"failures"``,
        ``"planned"`` outages (preventive maintenance that takes time),
        ``"corrective"`` actions (repairs, at each failure),
        ``"preventive"`` actions (maintenance, taking time or not) and
        ``"inspections"`` (none)."""
        assert self.unit_events is not None, "counts were not asked for"
        counted = self.unit_events.events
        rows = self._early(
            np.asarray(x, dtype=float),
            lambda x: np.array(list(counted(x).values())),
            lambda early, since: np.array(list(early.events(since).values())),
        )
        return dict(zip(KINDS, rows))

    def replacing(self, x: np.ndarray) -> np.ndarray:
        """How many of its preventive actions before each time ``x`` replace
        the unit, where the rest restore it only partly."""
        events = self.unit_events
        assert events is not None and events.replacing is not None
        return self._early(
            np.asarray(x, dtype=float),
            lambda x: events.replacing.before(x, events.preventive_rate),
            lambda early, since: early.replacing(since),
        )

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The unit's expected failures (``events``) per unit of time at
        each time ``x``, but for those at exact times (``atoms``): at its
        failure rate while it is up, where that is constant."""
        if self.constant is not None:
            return self.constant * self.at(x)
        assert self.unit_events is not None, "counts were not asked for"
        rate = self.unit_events.rate
        return self._early(
            np.asarray(x, dtype=float),
            lambda x: np.where(x < self.start, 0.0, rate(x)),
            lambda early, since: early.intensity(since),
        )

    def atoms(self, stop: float) -> Atoms:
        """The unit's events at exact times before ``stop``."""
        assert self.unit_events is not None, "counts were not asked for"
        return self.unit_events.atoms(stop)

    @property
    def settle(self) -> float:
        """The time after which the curve is constant."""
        settled = self.long_run_down is not None
        return float(self.times[-1]) if settled else np.inf

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down at each time ``x`` (0 until its
        early grid starts, whatever the rounding of its own)."""
        x = np.asarray(x, dtype=float)
        return self._early(
            x,
            lambda x: np.where(x < self.start, 0.0, self._own_down(x)),
            lambda early, since: early.down_at(since),
        )

    def _own_down(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down on its own grid, whatever its
        early grid."""
        out = self._grid_down(x)
        for probability, start, sf, splits in self.dips:
            after = x >= start
            out[after] += probability * sf(
                since_start(x[after], start, splits)
            )
        for part in self.followed:
            out += part.at(x)
        out = np.clip(out, 0.0, 1.0)
        if self.long_run_down is not None:
            out[x > self.times[-1]] = self.long_run_down
        return out

    def _grid_down(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down on its grid, without its dips:
        read between the points (see ``_read``) but for its first unit's
        failures, known at any time.

        A life's failures often rise from 0 as a power of the time (a
        Weibull's), and so bend within the first cells as no parabola
        does, however short the step. So those of a cell are taken out of
        what is read there (at the linear density the grid gives them),
        for the share of them still down a step later, and added as they
        are at ``x``: the same at the points, and over the cell. So are they
        an exact repair time later, as they are back (``_turns``).

        In the cell it can first fail in (``_opens``: the first, but for
        a life with an offset) the units are down that have failed in it,
        for the share of them still down (``_opening``), which falls
        across the first as repairs end (``_back``) and across any other on a
        line: so a tiny probability keeps its digits, and is 0
        before a unit can fail, where the grid's own representation
        spreads the failures of the cell over the whole of it."""
        first, step, opens = self.terms[0], self.times[1], self._opens
        if self._between is None:
            # A cell's mean is that of its ends and a sixth of its bend.
            means = self._cell_downtime() / step
            ends = self.down[1:]
            if self.bent is not None:
                # What is kept apart from a point on is not in the cell
                # before it.
                stop = int(np.rint(self.bent.since / step))
                ends = ends.copy()
                ends[stop - 1] += self.bent.at(self.times[[stop]])[0]
            bends = 6.0 * means - 3.0 * (self.down[:-1] + ends)
            known, ends = None, ends.copy()
            if self._turns:
                known = first.cdf(self.times)
                for late, share in self._turns:
                    cells = len(ends) - late
                    ends[late:] -= share * first.weights[:cells]
                    bends[late:] += share * first.slopes[:cells]
            self._between = (
                np.append(ends, self.down[-1]),
                np.append(bends, 0.0),
                known,
                self._opening(float(means[opens])),
            )
        ends, bends, known, shares = self._between
        out = _read(self.times, self.down, bends, x, ends)
        start, end = self.times[opens : opens + 2]
        opening = (x >= start) & (x < end)
        if opening.any():
            s = (x[opening] - start) / step
            soon, late, others = shares
            back = s if opens else self._back(x[opening])
            out[opening] = (
                self.first_failures(x[opening]) * (soon + back * (late - soon))
                + (1.0 - s) * self.down[opens]
                + s * others
            )
        cell = np.searchsorted(self.times, x, side="right") - 1
        for late, share in self._turns:
            on = ~opening & (cell >= late) & (x < self.times[-1])
            since = x[on] - self.times[late]
            out[on] += share * (first.cdf(since) - known[cell[on] - late])
        return out

    @cached_property
    def _turns(self) -> List[Tuple[int, float]]:
        """The steps after which what is down of the first unit's failures
        changes as they come, whatever their density, and by what share of
        them: in the step they fail in it rises by those still down a step
        later, and it falls by those back after a repair of an exact time (on
        the grid's points, and of more than next to none)."""
        first, step = self.terms[0], self.times[1]
        if first.cdf is None or first.slopes is None:
            return []
        turns = [(0, float(first.sf(self.times[1:2])[0]))]
        ended = _ended(first.sf)
        for time, chance in _atoms(ended, first.splits, self.times[-1]):
            late = int(np.rint(time / step))
            on_it = abs(time - self.times[late]) <= 1e-9 * time
            if on_it and late > 0 and chance > _TURNS:
                turns.append((late, -chance))
        return turns

    @cached_property
    def _soonest(self) -> List[float]:
        """The least that a repair of its first unit's failure takes, if what
        is down turns there (see ``_suddenly_from``)."""
        first = self.terms[0]
        least = _suddenly_from(first.sf, first.splits)
        return [least] if least and first.cdf is not None else []

    def _kinks(self) -> np.ndarray:
        """The times just after which it may go as any power of the time since:
        when its first unit can first fail, and be back (see ``_turns``); when
        it comes to its age, if it is followed alone; and when a dip of a time
        that varies can first be over."""
        starts = [self.start]
        if self.bent is not None:
            starts.append(self.bent.since)
        turns = [self.times[late] for late, _ in self._turns] or [0.0]
        turns += self._soonest
        dips = [
            start + _time_range(sf, splits)[0]
            for _, start, sf, splits in [*self.dips, *self.left_out]
        ]
        # (One that is left out is that of a unit that is put in by then.)
        for _, start, sf, splits in self.left_out:
            dips.append(start + _time_range(sf, splits)[1])
        return np.unique(np.append(np.add.outer(starts, turns), dips))

    def _opening(self, mean: float) -> Tuple[float, float, float]:
        """How the cell it can first fail in is read (see ``_grid_down``):
        the share of the units failed in it that are still down, at its
        start and at its end, and what else is down at its end (maintained,
        or failed in a step as long as a life).

        From 0, the share at the start is of those down at once, and the
        early grids make the step short beside a repair. After an offset there
        are none, and a repair may be far shorter than the step: the share is
        what gives the cell its own ``mean`` (that of the grid's
        representation)."""
        opens, step = self._opens, self.times[1]
        cell = self.times[opens : opens + 2]
        at_once = float(self.terms[0].sf(np.zeros(1))[0])
        by_end = float(self.first_failures(cell[1:])[0])
        down = min(max(float(self.down[opens + 1]), 0.0), at_once * by_end)
        late = down / by_end if by_end > 0.0 else 0.0
        others = float(self.down[opens + 1]) - down
        if opens == 0:
            return at_once, late, others
        # The means over the cell of those failed, and of them times how
        # far across it they are.
        failed, later = (
            _sf_moments(
                self.first_failures,
                cell,
                cell[:1],
                step,
                self.terms[0].cdf_splits,
                powers=2,
            )[:, 0]
            / step
        )
        rest = mean - 0.5 * (float(self.down[opens]) + others) - late * later
        soon = rest / (failed - later) if failed > later else at_once
        return soon, late, others

    def _back(self, x: np.ndarray) -> np.ndarray:
        """How much of what the share of the units failed that are still down
        falls by across the first cell it has fallen by at each ``x`` in it:
        as many of them as are back by then, if they fail as a power of the
        time (each of ``_HALFWAY``'s equal parts of them halfway through
        it)."""
        ended, step = _ended(self.terms[0].sf), self.times[1]
        half, one = self.first_failures(step * np.array([0.5, 1.0]))
        since = np.ones(1)
        if one > half > 0.0:
            since = 1.0 - _HALFWAY ** (1.0 / np.log2(one / half))
        by = np.multiply.outer(np.append(x, step), since)
        back = np.mean(ended(by.ravel()).reshape(by.shape), axis=1)
        back -= ended(np.zeros(1))
        return back[:-1] / back[-1] if back[-1] > 0.0 else x / step

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``down_at`` from 0 to each ``x``, its expected
        time down: its grid's part (``grid_downtime``); its dips', exact
        at any time, by adaptive quadrature (``_integral_to``); what is
        followed by itself, exactly against its reading; and its early
        grid's up to that grid's end (none before its start)."""
        x = np.asarray(x, dtype=float)
        if self.early is None:
            return self._own_downtime(x)
        out = np.zeros(len(x))
        since, end = x - self.start, self.early.times[-1:]
        inside, past = (since > 0.0) & (since <= end[0]), since > end[0]
        out[inside] = self.early.downtime(since[inside])
        if past.any():
            out[past] = (
                self.early.downtime(end)[0]
                + self._own_downtime(x[past])
                - self._own_downtime(self.start + end)[0]
            )
        return out

    def failed_time(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``failed_at`` from 0 to each ``x``, its expected
        time in a repair (see ``downtime``)."""
        if self.failed_curve is None:
            return self.downtime(x)
        return self.failed_curve.downtime(x)

    def _own_downtime(self, x: np.ndarray) -> np.ndarray:
        """``downtime`` on its own grid, whatever its early grid."""
        end = self.times[-1]
        settled = self.long_run_down
        past = x > end
        if settled is not None and past.any():
            # It holds its long-run value past its end.
            inside = np.append(x[~past], end)
            values = self._own_downtime(inside)
            out = np.empty(len(x))
            out[~past] = values[:-1]
            out[past] = values[-1] + (x[past] - end) * settled
            return out
        out = self.grid_downtime(x)
        for probability, start, sf, splits in self.dips:
            out += probability * _integral_to(sf, splits, x - start)
        for part in self.followed:
            out += part.integral(x)
        return out

    def grid_downtime(self, x: np.ndarray) -> np.ndarray:
        """The integral from 0 to each ``x`` of its probability of being
        down on its grid as it is read there (``_grid_down``, without its
        dips): over whole cells, the grid's own (``_cell_downtime``), which
        the reading has, but in the one it can first fail in; over that
        one, and the part of a cell to ``x``, by quadrature (``_part``).
        Past its end it holds its last value."""
        x = np.asarray(x, dtype=float)
        if self._grid_running is None:
            cells, opens = np.array(self._cell_downtime()), self._opens
            cells[opens] = self._part(*self.times[opens : opens + 2, None])[0]
            self._grid_running = np.append(0.0, np.cumsum(cells))
        last = len(self.times) - 1
        k = np.clip(np.searchsorted(self.times, x, side="right") - 1, 0, last)
        out = self._grid_running[k]
        past = k == last
        out[past] += (x[past] - self.times[-1]) * self.down[-1]
        part = ~past & (x > self.times[k])
        if part.any():
            out[part] += self._part(self.times[k[part]], x[part])
        return out

    def _part(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """The integral of ``_grid_down`` from each of ``starts``, points
        of its grid, to each of ``ends``, in the cells after them: by the
        quadrature the cells' masses are worked out by
        (``_cell_integrals``), but that one from a time after which it goes
        as any power of the time since (``_kinks``: 0, say) is cut in halves
        towards it, which gives such a power's integral to about 1e-8 of
        itself."""
        halves = np.append(0.5 ** np.arange(1, _HALVES), 0.0)
        kinks = self._kinks()
        cell, kink = np.nonzero(
            (starts[:, None] <= kinks) & (kinks < ends[:, None])
        )
        early = np.multiply.outer(ends[cell] - kinks[kink], halves)
        early = (kinks[kink, None] + early).ravel()
        edges = np.unique(np.concatenate([starts, ends, early]))
        splits = self.terms[0].cdf_splits
        to = np.cumsum(_cell_integrals(self._grid_down, edges, splits))
        to = np.append(0.0, to)
        return (
            to[np.searchsorted(edges, ends)]
            - to[np.searchsorted(edges, starts)]
        )

    def _cell_downtime(self) -> np.ndarray:
        """The integral over each cell of its probability of being down on
        its grid, by product integration, worked out once: of the grid's
        own representation of it, which its values at its points are,
        between them as well as at them. A unit of down periods started at
        grid point ``t_j`` is spread over its hat (``V`` of the triangular
        density on ``[-h, h]``), and down at ``x`` with probability
        ``E[sf(x - t_j - V)]``; one started in a cell at a linear density
        likewise (see ``_survival_weights``). So each cell's integral is
        the grid's terms convolved with kernels of the lag
        (``_lag_kernels``), from the moments of ``sf`` over the lag cells by
        the grid's cell quadrature: by FFT, its rounding that of the
        convolution's largest terms, as the grid's own values are."""
        if self._grid_cells is not None:
            return self._grid_cells
        h, n = float(self.times[1]), len(self.times)
        edges = h * np.arange(n + 1)
        convolve = _Spectra(n).convolve
        kernels: Dict[int, np.ndarray] = {}
        total = np.zeros(n - 1)
        for term in self.terms:
            if id(term.sf) not in kernels:
                moments = _grid_moments(term.sf, edges, term.splits, 3)
                kernels[id(term.sf)] = _lag_kernels(
                    np.concatenate([np.zeros((3, 1)), moments], axis=1)
                )
            hat, flat, slope = kernels[id(term.sf)]
            if term.slopes is None:
                parts = [(term.weights, hat)]
            else:
                parts = [(term.weights, flat), (term.slopes, slope)]
            for lattice, kernel in parts:
                total += convolve(lattice[:n], kernel)[1:]
        if self.bent is not None:
            total -= np.diff(self.bent.integral(self.times))
        self._grid_cells = total
        return total

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` between which the curve is
        smooth."""
        parts = [self.times, self.breaks(start, stop)]
        if self.early is not None:
            begin = self.start
            parts.append(begin + self.early.knots(start - begin, stop - begin))
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which the curve bends other
        than at its grid's points (see ``curve_breaks``): the grid's ends,
        where it starts, just after that, and its dips'."""
        parts = [np.append(self.times[[0, -1]], self.start)]
        for _, begin, _, splits in [*self.dips, *self.left_out]:
            parts.append(begin + np.append(0.0, splits))
        parts += [part.knots(start, stop) for part in self.followed]
        if self.early is not None:
            # Its ends are in its breaks.
            begin = self.start
            own = self.early.breaks(start - begin, stop - begin)
            # (No nearer its start than a piece's points are told apart.)
            apart = own > 8.0 * np.spacing(begin)
            parts.append(begin + own[(own <= 0.0) | apart])
        else:
            # Closing in on where its life starts, as far as a new unit
            # still likely fails nearer (at a rate with no bound: two such
            # units started together take their system down there).
            near = self.times[1] * 2.0 ** -np.arange(48.0, 0.0, -1.0)
            failed = self.first_failures(np.append(0.0, near))
            parts.append(near[failed[1:] - failed[0] > 1e-6])
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which a down time followed apart
        from its grid may start or end, for many units at once (see
        ``curve_jumps``)."""
        times = self._jumps
        if self.early is not None:
            begin = self.start
            early = self.early.may_jump(start - begin, stop - begin)
            times = np.append(times, begin + early)
        return times[(times >= start) & (times <= stop)]

    @cached_property
    def _jumps(self) -> np.ndarray:
        """Those times, but for its early grids'."""
        parts = [np.empty(0)]
        for _, begin, sf, splits in self.dips:
            together = ending_together(sf, splits)
            parts.append(begin + np.append(0.0, together))
        parts += [part.may_jump(0.0, np.inf) for part in self.followed]
        return np.concatenate(parts)

    @cached_property
    def exact_times(self) -> np.ndarray:
        """The times at which it may jump, or its events be counted, for many
        units at once, in order."""
        times = self._jumps
        if self.unit_events is not None:
            times = np.append(times, self.atoms(np.inf).times)
        return np.unique(times)

    def leaving(self, at: float, end: float) -> tuple:
        """What comes of the units put in before the time ``at`` from then on,
        by ``end`` (``_kept_in_service.Leaving``), and when the first unit
        from then on is put in (``_kept_in_service.PutIn``, each of those it
        may be), of a curve worked out with its ``successors``."""
        assert self.unit_events is not None
        return self.kept.leaving(at, end, self.unit_events.all_failures)

    def grids(self) -> list:
        """Its grid, to its end, and its early grids, each to its own
        (see ``curve_grids``)."""
        if len(self.times) < 2:
            return []
        out = [Grid(float(self.times[1]), float(self.times[-1]))]
        if self.early is not None:
            out += [grid.later(self.start) for grid in self.early.grids()]
        return out

    def _on_grid(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down on its grid alone, without its
        dips."""
        out = self._grid_down(x)
        if self.long_run_down is not None:
            out[x > self.times[-1]] = self.long_run_down
        return out

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change at each ``x`` (see ``_rates.derivative``): its
        grid's by differences (see ``_rates.differences``), which are
        second order a step apart, less its dips' exactly, each from its
        down time's density (``_density``), and what is ``followed`` by
        itself. A dip far shorter than a step (a few hours'
        maintenance on a grid of days) would be smoothed over by the
        differences of the whole curve."""
        x = np.asarray(x, dtype=float)
        return self._early(
            x,
            lambda x: self._own_derivative(x, scale),
            lambda early, since: early.derivative(since, scale),
            rate=True,
        )

    def _own_derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change on its own grid, whatever its early grid."""
        from repyability.rbd._rates import differences

        # (A kink may be a rounding after the time it stands for.)
        kinks = self._kinks()
        x = on_dates(x, kinks)
        ends = np.concatenate([self.times[[0, -1]], kinks])

        def breaks(start: float, stop: float) -> np.ndarray:
            return ends[(ends >= start) & (ends <= stop)]

        # (Soon after its first unit can fail it may go as any power of the
        # time since, between the points too: over a small part of that. So it
        # may as that one is back, but how fast it is, is known by itself.)
        since = x - self.start
        soon = np.maximum(_NEAR_KINK * since, 1024.0 * np.spacing(self.start))
        within = np.where(since > 0.0, soon, np.inf)

        first = self.terms[0]
        back = [(self.times[late], by) for late, by in self._turns if late]

        def on_grid(x: np.ndarray) -> np.ndarray:
            """What its grid has, but for what finer ones take the place
            of, and its first unit's return from a repair of an exact
            time."""
            out = self._on_grid(x)
            if self.moments is not None:
                out = out - self.moments.on_grid(x)
            for late, by in back:
                out = out - by * first.cdf(np.maximum(x - late, 0.0))
            return out

        if self.moments is not None:
            ends = np.append(ends, self.moments.ends)
        part = _GridPart(on_grid, breaks, self.grids()[:1])
        out = differences(part, x, scale, within)
        for probability, start, sf, splits in self.dips:
            after = x >= start
            if after.any():
                since = since_start(x[after], start, _time_range(sf, splits))
                out[after] += probability * _density(sf, since, splits)
        for late, by in back:
            begins = self.start + late
            after = x >= begins
            out[after] -= by * self._first_failing(x[after] - begins)
        for part in self.followed:
            out -= part.rate(x)
        if self.left_out and np.any(x == 0.0):
            # None are in yet, but for those that fail as they are put in,
            # dead on arrival.
            failing = float(self.intensity(np.zeros(1))[0])
            out[x == 0.0] = -failing * float(first.sf(np.zeros(1))[0])
        if self.long_run_down is not None:
            out[x > self.times[-1]] = 0.0
        return out

    def _first_failing(self, since: np.ndarray) -> np.ndarray:
        """How fast its first unit fails, so long after it first can (then
        just after it)."""
        cdf, start = self.terms[0].cdf, self.start
        splits, pdf = self.terms[0].cdf_splits, self.terms[0].pdf
        assert cdf is not None
        life = Survival(
            lambda s: 1.0 - cdf(start + s), lambda s: cdf(start + s)
        )
        known = (
            np.zeros(len(since), dtype=bool) if pdf is None else since > 0.0
        )
        out = np.empty(len(since))
        if known.any():
            out[known] = pdf(start + since[known])
        if not known.all():
            splits = np.asarray(splits, dtype=float) - start
            out[~known] = _density(life, since[~known], splits)
        return out


class Remaining:
    """What is left of a down time from each time on: its survival function
    ``sf`` (quantiles ``splits``) integrated from there, once, twice and three
    times.

    Repairs that began at a rate ``a - b u``, ``u`` before an instant, and
    begin no more after it are under way ``s`` after it with the probability
    ``integral of (a - b u) sf(s + u) du = a P1(s) - b P2(s)``, ``P1`` and
    ``P2`` the first two of them (see ``Bends``)."""

    def __init__(self, sf: Callable, splits):
        q = np.asarray(splits, dtype=float)
        self.sf = sf
        #: The times it is integrated between, from 0.
        self.splits = np.unique(np.append(0.0, q[q > 0.0]))
        # From each of them on, from the last back (past which there is none).
        cells = self._up_to(self.splits[:-1], self.splits[1:])
        past = np.zeros((3, len(self.splits)))
        for i in range(len(self.splits) - 2, -1, -1):
            width = self.splits[i + 1] - self.splits[i]
            past[:, i] = cells[:, i] + self._later(past[:, i + 1], width)
        self._past = past

    def _up_to(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``integral from a to b of sf(v) (v - a) ** p / p! dv``, ``p`` 0, 1
        and 2 (a row each), by Gauss-Legendre quadrature."""
        x, w = _REMAINING
        half = 0.5 * (b - a)
        since = half[:, None] * (1.0 + x)
        at = a[:, None] + since
        values = np.asarray(self.sf(at.ravel()), dtype=float)
        values = values.reshape(at.shape) * w * half[:, None]
        weighted = values * since
        return np.array(
            [
                values.sum(axis=1),
                weighted.sum(axis=1),
                0.5 * (weighted * since).sum(axis=1),
            ]
        )

    @staticmethod
    def _later(past: np.ndarray, width) -> np.ndarray:
        """The integrals from a time ``width`` before that of ``past``, of
        what is past it."""
        first, second, third = past
        return np.array(
            [
                first,
                second + width * first,
                third + width * second + 0.5 * width**2 * first,
            ]
        )

    def __call__(self, s: np.ndarray) -> np.ndarray:
        """The three integrals from each time ``s`` on, a row each."""
        s = np.asarray(s, dtype=float)
        out = np.zeros((3, len(s)))
        within = s < self.splits[-1]
        s = s[within]
        if s.size:
            i = np.searchsorted(self.splits, s, side="right")
            end = self.splits[i]
            later = self._later(self._past[:, i], end - s)
            out[:, within] = self._up_to(s, end) + later
        return out


class Stopped:
    """The repairs under way after a time ``since``, of failures that came
    until then at a rate ``rate - slope u``, ``u`` before it, and come no more:
    of a repair whose ``Remaining`` is ``left``."""

    def __init__(
        self, since: float, rate: float, slope: float, left: Remaining
    ):
        self.since = since
        self._weights = np.array([rate, -slope])
        self.left = left

    def _from(self, x: np.ndarray, value: Callable) -> np.ndarray:
        """``value`` at the times since they stopped (0 before)."""
        out = np.zeros(len(x))
        on = x >= self.since
        out[on] = value(x[on] - self.since)
        return out

    def at(self, x: np.ndarray) -> np.ndarray:
        """The probability of being in one at each time ``x``."""
        return self._from(x, lambda s: self._weights @ self.left(s)[:2])

    def integral(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``at`` to each ``x``."""
        whole = self._weights @ self.left(np.zeros(1))[1:]
        return self._from(
            x, lambda s: whole - self._weights @ self.left(s)[1:]
        )

    def rate(self, x: np.ndarray) -> np.ndarray:
        """The rate at which ``at`` changes at each ``x``."""

        def rate(s: np.ndarray) -> np.ndarray:
            return -self._weights @ [self.left.sf(s), self.left(s)[0]]

        return self._from(x, rate)

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times in ``[start, stop]`` between which it is smooth."""
        times = self.since + self.left.splits
        return times[(times >= start) & (times <= stop)]

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """None: they end one by one, as they began."""
        return np.empty(0)


class Own(NamedTuple):
    """Units put into service, each as new, at one exact time of a block
    interval, ``after`` its start; or once a down time going on at its start
    is over (``after`` 0). ``curve`` is their own from then on (see
    ``unit_curve``), with that down time as its maintenance. Its functions
    take times ``s`` after the interval's start."""

    after: float
    curve: Any

    def _read(self, s: np.ndarray, value: Callable) -> np.ndarray:
        """``value`` at the times since they were put into service (0
        before)."""
        out = np.zeros(len(s))
        since = s - self.after
        on = since >= 0.0
        out[on] = value(since[on])
        return out

    @property
    def _failed(self):
        """The curve of their probability of being in a repair."""
        return self.curve.failed_curve or self.curve

    def failed(self, s: np.ndarray) -> np.ndarray:
        """The probability of being in a repair at each ``s``."""
        return self._read(s, self._failed.down_at)

    def failures(self, s: np.ndarray) -> np.ndarray:
        """The expected failures by each ``s``."""
        return self._read(s, lambda x: self.curve.events(x)["failures"])

    def time(self, s: np.ndarray) -> np.ndarray:
        """The expected time in a repair by each ``s``."""
        return self._read(s, self._failed.downtime)

    def rate(self, s: np.ndarray, scale: float) -> np.ndarray:
        """The rate at which ``failed`` changes at each ``s``."""
        return self._read(s, lambda x: -self._failed.derivative(x, scale))

    def breaks(self, stop: float) -> np.ndarray:
        """The times to ``stop`` at which they are put into service, or
        their curve bends (see ``curve_breaks``)."""
        within = self._failed.breaks(0.0, max(stop - self.after, 0.0))
        return self.after + np.append(0.0, within)

    def may_jump(self, stop: float) -> np.ndarray:
        """The times to ``stop`` at which many of them may fail or be back
        at once (see ``curve_jumps``): as they are put in, if some are dead on
        arrival, and where their curve may jump."""
        start = np.zeros(1)
        within = curve_jumps(self._failed, 0.0, max(stop - self.after, 0.0))
        dead = self._failed.down_at(start) > 0.0
        return self.after + np.append(start[dead], within)


class Lasting:
    """The repairs of failures before a block time that go on past it, where
    the interval before had a finer grid than this one: the probability of one
    (``values``) at the finer points ``at`` from the block time on, linear
    between them. It has the functions of ``Own``, but of repairs alone: they
    end, and nothing fails. ``still`` is the probability, at the same points,
    of being down in any way that is to end so."""

    def __init__(self, at: np.ndarray, values: np.ndarray, still: np.ndarray):
        self.at, self.values, self.still = at, values, still
        cells = 0.5 * np.diff(at) * (values[1:] + values[:-1])
        self.held = np.append(0.0, np.cumsum(cells))

    def first(self) -> "First":
        """The down time that is left of those that are ``still`` down."""
        lasts = self.still / self.still[0]
        levels = np.append(
            np.linspace(0.95, 0.05, 19), 10.0 ** -np.arange(2, 13)
        )
        return First(
            down_sf=lambda s: np.interp(s, self.at, lasts, right=0.0),
            down_splits=np.interp(-levels, -lasts, self.at),
            maintenance=True,
        )

    def failed(self, s: np.ndarray) -> np.ndarray:
        """The probability of being in one of them at each ``s``."""
        return np.interp(s, self.at, self.values, right=0.0)

    def failures(self, s: np.ndarray) -> np.ndarray:
        """No failures."""
        return np.zeros(len(s))

    def time(self, s: np.ndarray) -> np.ndarray:
        """The expected time in one of them by each ``s``."""
        return np.interp(s, self.at, self.held)

    def rate(self, s: np.ndarray, scale: float) -> np.ndarray:
        """The rate at which ``failed`` changes at each ``s``."""
        slopes = np.append(np.diff(self.values) / np.diff(self.at), 0.0)
        return slopes[np.searchsorted(self.at, s, side="right") - 1]

    def breaks(self, stop: float) -> np.ndarray:
        """No times but those at which the repairs under way end anyway
        (``Bends.breaks``)."""
        return np.empty(0)

    may_jump = breaks


class Bends:
    """How a unit's values over a block interval go between the points of its
    grid: as those of the units put into service at an exact time go (each of
    ``own``, see ``Own``), whose failures and repairs start there; as those
    carried from an interval of a finer grid end (``Lasting``, among ``own``
    too); and as the repairs under way at the interval's start end (each
    taking the time ``left`` is of), which no later ones make up for: units
    replaced then, all at once, fail at the rate they did no more.

    Each function gives a row for each of ``own`` and two for those repairs,
    for failures at a rate of 1 until the start and for a rate that rose to
    0 there by 1 a unit of time: an interval's values are their sum, weighted
    by its own (see ``BlockAvailability.weights``), and what is left of them on
    its grid, which bends no more than the grid can follow."""

    def __init__(self, own: Tuple[Union[Own, Lasting], ...], left: Remaining):
        self.own = own
        self.left = left

    def failed(self, s: np.ndarray) -> np.ndarray:
        """The probability of being in a repair at each time ``s``."""
        first, second, _ = self.left(s)
        return np.array([*(own.failed(s) for own in self.own), first, -second])

    def failures(self, s: np.ndarray) -> np.ndarray:
        """The expected failures from the interval's start to each ``s``."""
        none = np.zeros(len(s))
        return np.array([*(own.failures(s) for own in self.own), none, none])

    def time(self, s: np.ndarray) -> np.ndarray:
        """The integral of ``failed`` from the interval's start to ``s``."""
        (_, second, third), at = self.left(s), self.left(np.zeros(1))
        rows = [own.time(s) for own in self.own]
        return np.array([*rows, at[1] - second, third - at[2]])

    def rate(self, s: np.ndarray, scale: float) -> np.ndarray:
        """The rate at which ``failed`` changes at each ``s``."""
        rows = [own.rate(s, scale) for own in self.own]
        return np.array([*rows, -self.left.sf(s), self.left(s)[0]])

    def breaks(self, stop: float) -> np.ndarray:
        """The times to ``stop`` after an interval's start between which they
        are smooth."""
        times = [self.left.splits, *(own.breaks(stop) for own in self.own)]
        together = np.unique(np.concatenate(times))
        return together[together <= stop]


def _cell_means(values: np.ndarray) -> np.ndarray:
    """The mean over each cell of a grid of what is on its points
    ``values``, on the parabolas ``BlockCurve`` reads between them."""
    bend = -0.25 * np.pad(np.diff(values, 2), 1, mode="edge")
    return 0.5 * (values[1:] + values[:-1]) + (bend[1:] + bend[:-1]) / 6.0


class BlockCurve:
    """A unit's point availability under block replacement, from new, or
    from a block time (see ``_block_replacement.BlockAvailability``), the
    last interval repeating once it has settled. Replaced on condition (see
    ``_condition_replacement.condition_availability``), the block times
    are its inspections, which it counts too.

    What it is down for is read from the grid where it began at a failure's
    time (its repairs), but for what bends there between the points, which is
    read as it is (``Bends``); and exactly where it began at a time known: its
    replacements, and what it was in at the start. Its expected failures are
    read as its repairs are, so that they, the probability of being down and
    its integral go together; those of units dead on arrival, which are put
    in together with the others, are counted by these (``_dead``)."""

    def __init__(self, result):
        self.interval = float(result.interval)
        self.grid = result.grid
        self.step = float(result.grid[1] - result.grid[0])
        self.replaced = result.replaced
        self.replace = result.replace
        self.failures = result.failures
        self.begun = result.begun
        #: When those of them can first be over, if not at once.
        self.ends = sorted(
            one.time.least - one.since
            for one in self.begun
            if one.time.fixed is not None or one.time.least > one.since
        )
        self.inspected = result.inspected
        self.odds = result.odds
        self.bends = result.bends
        self.weights = result.weights
        #: Its probability of being in a repair and its expected failures at
        #: the grid's points, but for what bends between them.
        self._failed = result.failed - self.weights @ self.bends.failed(
            self.grid
        )
        self._counted = result.failures - self.weights @ self.bends.failures(
            self.grid
        )
        #: How many block times after its own a replacement may last past.
        self.past = max(
            0, int(np.ceil(self.replace.tail() / self.interval)) - 1
        )
        last = len(self.replaced) - 1
        self.settle = last * self.interval if result.settled else np.inf
        self.period = self.interval if result.settled else None

    def _whole(self, values: np.ndarray, k: np.ndarray) -> np.ndarray:
        """The sum of ``values`` (one per interval, the last repeating) over
        the intervals before the ``k``-th."""
        rows = len(values)
        running = np.concatenate([[0.0], np.cumsum(values)])
        inside = np.minimum(k, rows).astype(int)
        return running[inside] + np.maximum(k - rows, 0.0) * values[-1]

    def _blocks_before(self, x: np.ndarray) -> np.ndarray:
        """How many block times, 0 among them, are before each ``x``."""
        due = multiples_before(x, self.interval)
        return np.where(x > 0.0, due + 1.0, 0.0)

    def _followed(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The expected failures, before each time ``x``, of the units that
        work as they are put in, interval by interval, and the replacements
        at the block times: the k-th with probability ``replaced[k]`` (none
        at 0 from new)."""
        k, s = self._place(x)
        failures = self._whole(self.failures[:, -1], k) + self._read(
            k, s, self._counted, self.bends.failures, rising=True
        )
        return failures, self._whole(self.replaced, self._blocks_before(x))

    def _put_in(self, x: np.ndarray) -> np.ndarray:
        """The expected units put into service before each time ``x`` that
        work as they are: one for each failure of one and each replacement,
        and one if it was down as its first block time was taken, but that
        which it waits for."""
        up = self.replaced if self.inspected is None else self.inspected
        waits = self.down_at(np.nextafter(x, 0.0))
        put_in = 1.0 - up[0] - waits + sum(self._followed(x))
        return np.where(x > 0.0, put_in, 0.0)

    def _dead(self, x: np.ndarray) -> np.ndarray:
        """The expected failures of units dead on arrival before each time
        ``x``: of those put in from each time after the start, the ``odds``
        for each that works."""
        out, last = np.zeros(len(x)), 0.0
        for at, odds in self.odds:
            if odds != last:
                put_in = self._put_in(x) - self._put_in(np.array([at]))
                out = out + (odds - last) * np.where(x > at, put_in, 0.0)
            last = odds
        return out

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x`` (see
        ``GridCurve.events``): its failures, and its replacements at the
        block times, which take it down if they take time (have a time
        model); replaced on condition, its inspections, one at each block
        time it is up at."""
        x = np.asarray(x, dtype=float)
        failures, preventive = self._followed(x)
        planned = preventive if self.replace.model is not None else None
        inspections = None
        if self.inspected is not None:
            inspections = self._whole(self.inspected, self._blocks_before(x))
        return _events(
            failures + self._dead(x),
            planned,
            preventive=preventive,
            inspections=inspections,
        )

    def gradual_failures(self, x: np.ndarray) -> np.ndarray:
        """In the long run, its expected failures before each time ``x`` but
        for those at exact times (see ``atoms``): of units dead on arrival
        that a replacement puts in after no time, or a time that is known."""
        failures, preventive = self._followed(x)
        put_in = failures
        if self.replace.fixed is None:
            at_once = float(self.replace.cdf(np.zeros(1))[0])
            put_in = self._put_in(x) - at_once * preventive
        return failures + self.odds[0][1] * put_in

    def atoms(self, stop: float) -> Atoms:
        """The replacements at the block times before ``stop``, and the units
        dead on arrival of those put in at an exact time before it (see
        ``Atoms``): as a replacement ends that takes no time, or a time that
        is known, or as what the unit was in at the start does."""
        k = np.arange(int(self._blocks_before(np.array([stop]))[0]))
        weights = self.replaced[np.minimum(k, len(self.replaced) - 1)]
        times, zero = k * self.interval, np.zeros(len(k))
        takes, at_once = self.replace, float(self.replace.cdf(np.zeros(1))[0])
        planned = zero if takes.model is None else weights
        drop = planned * (1.0 - at_once)
        replaced = np.array([times, zero, planned, weights, drop, zero])
        rows = [replaced[:, weights > 0.0]]
        if takes.fixed is not None:
            times = times + takes.fixed
        else:
            weights = weights * at_once
        known = [one for one in self.begun if one.time.fixed is not None]
        back = [one.time.fixed - one.since for one in known]
        times = np.concatenate([times, np.array(back, dtype=float)])
        live = np.concatenate([weights, [one.chance for one in known]])
        since, odds = np.transpose(self.odds)
        zero = np.zeros(len(times))
        dead = live * odds[np.searchsorted(since, times, side="right") - 1]
        put_in = np.array([times, zero, zero, zero, zero, dead])
        rows.append(put_in[:, (dead > 0.0) & (times < stop)])
        return Atoms(*np.concatenate(rows, axis=1))

    def _place(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The interval each time falls in (``k``), and the time since its
        start (``s``, in ``[0, interval]``): a block time, ``k * interval``,
        starts its interval."""
        k = block_place(x, self.interval)
        return k, np.clip(x - k * self.interval, 0.0, self.interval)

    def _on_grid(
        self,
        k: np.ndarray,
        s: np.ndarray,
        values: np.ndarray,
        rising: bool = False,
    ) -> np.ndarray:
        """``values`` on the grid, a row for each interval, at the times ``s``
        after the ``k``-th block time: between two points on the parabola
        that bends as they do about the two (as about the nearest, at an end
        of the interval), or for a count (``rising``) the nearest that never
        falls."""
        row = np.minimum(k, len(self.replaced) - 1).astype(int)
        last = len(self.grid) - 1
        position = s / self.step
        j = np.clip(np.floor(position).astype(int), 0, last - 1)
        u = position - j
        low, rise = values[row, j], values[row, j + 1] - values[row, j]
        bend = sum(
            0.25
            * (2.0 * values[row, i] - values[row, i - 1] - values[row, i + 1])
            for i in (np.maximum(j, 1), np.minimum(j + 1, last - 1))
        )
        if rising:
            bend = np.clip(bend, -rise, rise)
        return low + u * (rise + (1.0 - u) * bend)

    def _read(
        self,
        k: np.ndarray,
        s: np.ndarray,
        values: np.ndarray,
        bends: Callable,
        rising: bool = False,
    ) -> np.ndarray:
        """``_on_grid``, with what bends there more than it follows."""
        row = np.minimum(k, len(self.replaced) - 1).astype(int)
        bent = np.sum(self.weights[row].T * bends(s), axis=0)
        return self._on_grid(k, s, values, rising) + bent

    def failed_cells(self) -> np.ndarray:
        """Its expected time in a repair in each cell of its last interval's
        grid: the integral of its probability, as it is read (``_read``)."""
        bent = np.diff(self.weights[-1] @ self.bends.time(self.grid))
        return _cell_means(self._failed[-1]) * np.diff(self.grid) + bent

    def _begun(self, x: np.ndarray, k: np.ndarray, s: np.ndarray):
        """What began at an exact time before each time ``x`` (``s`` after
        the ``k``-th block time) and may still be going on: for each, the
        chance that it was begun, how long ago (see ``since_start``), the
        time it takes, and whether it is planned."""
        last, least = len(self.replaced) - 1, self.replace.least
        for back in range(self.past + 1):
            row = np.minimum(k - back, last).astype(int)
            chance = np.where(row < 0, 0.0, self.replaced[np.maximum(row, 0)])
            since = s + back * self.interval
            if least:
                # (What ends as a block time falls is over at it.)
                began = (k - back) * self.interval
                placed = since_start(x, began, [least])
                since = np.where(s > 0.0, placed, since)
            yield chance, since, self.replace, True
        for one in self.begun:
            since = since_start(x, -one.since, [one.time.least])
            yield one.chance, since, one.time, one.planned

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down at each time ``x``: in a repair
        after a failure, or in what began at an exact time."""
        x = np.asarray(x, dtype=float)
        k, s = self._place(x)
        out = self._read(k, s, self._failed, self.bends.failed)
        for chance, since, time, _ in self._begun(x, k, s):
            out = out + chance * time.sf(since)
        return np.clip(out, 0.0, 1.0)

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being in a repair at each time ``x`` (down
        unplanned): down, but not in a replacement (planned)."""
        x = np.asarray(x, dtype=float)
        k, s = self._place(x)
        out = self._read(k, s, self._failed, self.bends.failed)
        for chance, since, time, planned in self._begun(x, k, s):
            if not planned:
                out = out + chance * time.sf(since)
        return np.clip(out, 0.0, 1.0)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change at each ``x`` (see ``GridCurve.derivative``): its
        grid's by differences; what bends between its points' own; and the
        return of the units in what began at an exact time exactly, from the
        density of the time it takes."""
        from repyability.rbd._rates import differences

        def blocks(start: float, stop: float) -> np.ndarray:
            first = int(np.floor(start / self.interval))
            last = int(np.floor(stop / self.interval))
            times = self.interval * np.arange(first, last + 1, dtype=float)
            return times[(times >= start) & (times <= stop)]

        def on_grid(t: np.ndarray) -> np.ndarray:
            return self._on_grid(*self._place(t), self._failed)

        out = differences(_GridPart(on_grid, blocks, self.grids()), x, scale)
        x = np.asarray(x, dtype=float)
        k, s = self._place(x)
        row = np.minimum(k, len(self.replaced) - 1).astype(int)
        bent = self.weights[row].T * self.bends.rate(s, scale)
        out = out - np.sum(bent, axis=0)
        for chance, since, time, _ in self._begun(x, k, s):
            if time.model is not None:
                back = _density(time.law, since, knots(time.model))
                out = out + chance * back
        return out

    def _times(self, offsets: np.ndarray, start: float, stop: float):
        """The times in ``[start, stop]`` that are one of ``offsets`` after a
        block time, or at which what began at an exact time is likely to end
        (the quantiles of the time it takes)."""
        first = max(0, int(np.floor(start / self.interval)) - self.past)
        blocks = self.interval * np.arange(first, stop // self.interval + 1.0)
        after = [offsets, knots(self.replace.model)]
        ends = [knots(one.time.model) - one.since for one in self.begun]
        times = np.concatenate(
            [(blocks[:, None] + np.concatenate(after)).ravel()] + ends
        )
        return times[(times >= start) & (times <= stop)]

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` between which the curve is smooth:
        the grid in each interval, where it bends between its points, and
        where what began at an exact time is likely to end."""
        within = np.union1d(self.grid[:-1], self.bends.breaks(self.interval))
        return self._times(within, start, stop)

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which the curve bends other
        than at its grid's points (see ``curve_breaks``): the block times,
        where the curve bends after one of them (``Bends``), and where what
        began at an exact time is likely to end."""
        return self._times(self.bends.breaks(self.interval), start, stop)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which it may jump (see
        ``curve_jumps``): where units replaced together are taken down, if
        that takes time, and where many of them are back at once; where those
        put in at an exact time may; and where what it was in at the start
        may end for many at once."""

        def back(time) -> np.ndarray:
            return ending_together(time.sf, knots(time.model))

        first = max(0, int(start // self.interval) - self.past)
        k = np.arange(first, stop // self.interval + 1.0)
        row = np.minimum(k, len(self.replaced) - 1).astype(int)
        taken = back(self.replace)
        if self.replace.model is not None:
            taken = np.append(0.0, taken)
        after = [
            taken,
            *(own.may_jump(self.interval) for own in self.bends.own),
        ]
        chances = np.column_stack([self.replaced, self.weights])[row]
        parts = [back(one.time) - one.since for one in self.begun]
        for times, chance in zip(after, chances.T):
            blocks = self.interval * k[chance > 0.0]
            parts.append(np.add.outer(blocks, times).ravel())
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]

    def grids(self) -> list:
        """Its grid, in every interval (see ``curve_grids``)."""
        return [(self.step, np.inf)]


class InspectionCurve:
    """A unit with hidden failures, a constant failure ``rate``, and instant
    tests and repair every ``interval``, the last test ``phase`` before 0
    (0: tested at 0, as from new), and last known up ``since`` before 0 (at
    that test, by default, or since put into service after it): up with
    probability ``exp(-rate * u)``, ``u`` the time since it was last known
    up (at a test, after the first). It repeats from its first test on (from
    0, if it was last known up at its last test)."""

    def __init__(
        self,
        rate: float,
        interval: float,
        phase: float = 0.0,
        since: Optional[float] = None,
    ):
        self.rate = rate
        self.interval = interval
        self.period = interval
        self.phase = float(phase)
        self.since = self.phase if since is None else float(since)
        #: The first test after 0.
        self.first = interval - self.phase
        self.settle = 0.0 if self.since == self.phase else self.first

    def _since(self, x: np.ndarray) -> np.ndarray:
        """How long before each time ``x`` it was last known up."""
        return last_test(x, self.first, self.interval, self.since)[1]

    def at(self, x: np.ndarray) -> np.ndarray:
        return np.exp(-self.rate * self._since(x))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of having failed since it was last known up."""
        return -np.expm1(-self.rate * self._since(x))

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each time ``x``: at its rate
        while it is up."""
        return self.rate * self.at(np.asarray(x, dtype=float))

    def _failed(self, position: np.ndarray) -> np.ndarray:
        """The expected hidden failures from the calendar's start (a test)
        to each ``position`` on it."""
        whole = np.floor(position / self.interval)
        since = np.maximum(position - self.interval * whole, 0.0)
        per_test = -np.expm1(-self.rate * self.interval)
        return whole * per_test - np.expm1(-self.rate * since)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x`` (see
        ``GridCurve.events``): its hidden failures, at most one between
        two tests, ``1 - exp(-rate * u)`` by a time ``u`` after it was last
        known up; the tests; and the failures they find (each repaired
        then, as a corrective action)."""
        x = np.asarray(x, dtype=float)
        tests, _ = last_test(x, self.first, self.interval, strictly=True)
        per_test = -np.expm1(-self.rate * self.interval)
        if self.since == self.phase:
            failures = self._failed(x + self.phase)
            if self.phase:
                failures = failures - self._failed(np.array(self.phase))
            corrective = tests * per_test
        else:
            # Up to the first test, from when it was last known up; from
            # then on, as from a test.
            known = np.exp(-self.rate * self.since)
            head = known - np.exp(
                -self.rate * (self.since + np.minimum(x, self.first))
            )
            later = np.maximum(x - self.first, 0.0)
            failures = head + np.where(tests > 0, self._failed(later), 0.0)
            found = -np.expm1(-self.rate * (self.since + self.first))
            corrective = np.where(
                tests > 0, found + (tests - 1.0) * per_test, 0.0
            )
        return _events(failures, corrective=corrective, inspections=tests)

    def atoms(self, stop: float) -> Atoms:
        """None: a test, in no time, takes nothing down."""
        return Atoms.none()

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The tests in ``[start, stop]``, and times between them close
        enough (``rate`` times the gap at most 1/4) for quadrature to be
        exact to rounding."""
        return _tested_knots(self.rate, self.first, self.interval, start, stop)


class PartialTestCurve:
    """A unit with hidden failures, a constant failure ``rate``, and instant
    tests and repair, from new, whose tests can miss a failure: tested in
    full at ``offset`` (at 0, as new, with none) and at every ``per_full``
    tests after it, and every ``interval`` in between by a test that finds
    a failure with probability ``coverage`` (below 1). Up with probability
    ``exp(-rate * x)`` before its first test, then ``rho ** k * exp(-rate *
    u)``, ``k`` the tests since the last full one and ``u`` the time since
    the last, ``rho = 1 - (1 - coverage) * (1 - exp(-rate * interval))``
    (see ``RepairableRBD._tested_profile``). It repeats every full test's
    interval from its first test."""

    def __init__(
        self,
        rate: float,
        interval: float,
        offset: float,
        coverage: float,
        per_full: int,
    ):
        self.rate = rate
        self.interval = interval
        self.offset = float(offset)
        self.coverage = coverage
        self.per_full = per_full
        self.period = interval * per_full
        self.settle = self.offset
        missed = (1.0 - coverage) * -np.expm1(-rate * interval)
        #: log(rho).
        self.kept = float(np.log1p(-missed))
        #: The expected failures over a full test's cycle, all found by its
        #: end: (1 - rho ** per_full) / (1 - coverage).
        self.per_cycle = float(-np.expm1(per_full * self.kept)) / (
            1.0 - coverage
        )

    def _position(self, x: np.ndarray):
        """For times ``x`` from the first test on: the full tests' cycles
        since it, the tests since the last full one, and the time since
        the last test."""
        n, since = last_test(x, self.offset, self.interval)
        cycles, tests = np.divmod(n - 1.0, self.per_full)
        return cycles, tests, since

    def _log_up(self, x: np.ndarray) -> np.ndarray:
        """The log of its probability of being up at each time ``x``."""
        x = np.asarray(x, dtype=float)
        _, tests, since = self._position(np.maximum(x, self.offset))
        later = tests * self.kept - self.rate * since
        return np.where(x < self.offset, -self.rate * x, later)

    def at(self, x: np.ndarray) -> np.ndarray:
        return np.exp(self._log_up(x))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of having a failure not found yet."""
        return -np.expm1(self._log_up(x))

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each time ``x``: at its rate
        while it is up."""
        return self.rate * self.at(x)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x`` (see
        ``GridCurve.events``): its hidden failures (before the first test,
        at most one, which it finds; then, between two tests, at most one
        for a unit up after the first, ``rho ** j (1 - exp(-rate * u))``);
        the tests; and the failures they find, each repaired then: a
        failure in a cycle is found by its next test with probability
        ``coverage``, else by the full test that ends the cycle, so the
        ``j``-th test of a cycle finds ``coverage * rho ** (j - 1) * (1 -
        exp(-rate * interval))`` and the full test the rest."""
        x = np.asarray(x, dtype=float)
        c = self.coverage
        after = x > self.offset
        head = -np.expm1(-self.rate * np.minimum(x, self.offset))
        cycles, tests, since = self._position(np.maximum(x, self.offset))
        # Up after the k-th test with probability rho ** k: the failures in
        # its first k intervals, sum_j rho ** j (1 - e), are
        # (1 - rho ** k) / (1 - c).
        within = -np.expm1(tests * self.kept) / (1.0 - c) + np.exp(
            tests * self.kept
        ) * -np.expm1(-self.rate * since)
        failures = head + np.where(
            after, cycles * self.per_cycle + within, 0.0
        )
        tests, _ = last_test(x, self.offset, self.interval, strictly=True)
        later = np.maximum(tests - 1.0, 0.0)
        whole, rest = np.divmod(later, self.per_full)
        found = whole * self.per_cycle + c * -np.expm1(rest * self.kept) / (
            1.0 - c
        )
        corrective = np.where(after, head + found, 0.0)
        inspections = later + (after if self.offset else 0.0)
        return _events(
            failures, corrective=corrective, inspections=inspections
        )

    def atoms(self, stop: float) -> Atoms:
        """None: a test, in no time, takes nothing down."""
        return Atoms.none()

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The tests in ``[start, stop]``, and times between them close
        enough (``rate`` times the gap at most 1/4) for quadrature to be
        exact to rounding (before the first test too)."""
        return _tested_knots(
            self.rate, self.offset, self.interval, start, stop
        )


class SteadyCurve:
    """A unit in its long-run state from 0 (a stationary start, for a unit
    long in service whose state is not known): down with its long-run
    ``unavailability`` throughout, its failures and preventive maintenance
    at their long-run rates (taking it down, with ``takedown``), and a
    degrading unit in each stage with its long-run share of its up time,
    ``fractions``."""

    settle = 0.0
    period = None

    def __init__(
        self,
        unavailability: float,
        failure_rate: float = 0.0,
        preventive_rate: float = 0.0,
        takedown: bool = False,
        fractions: Optional[np.ndarray] = None,
        failed: Optional[float] = None,
    ):
        self.unavailability = float(unavailability)
        self.failure_rate = float(failure_rate)
        self.preventive_rate = float(preventive_rate)
        self.takedown = takedown
        self.fractions = fractions
        #: Its long-run probability of being in a repair (down unplanned;
        #: None: all its downtime).
        self.failed = failed

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return np.full(np.shape(x), self.unavailability)

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being in a repair at each time ``x`` (see
        ``GridCurve.failed_at``)."""
        if self.failed is None:
            return self.down_at(x)
        return np.full(np.shape(x), float(self.failed))

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``down_at`` from 0 to each ``x``."""
        return x * self.down_at(x)

    def failed_time(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``failed_at`` from 0 to each ``x``."""
        return x * self.failed_at(x)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each time ``x``."""
        return np.full(np.shape(x), self.failure_rate)

    def knots(self, start: float, stop: float) -> np.ndarray:
        return np.empty(0)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x``: at their
        long-run rates."""
        x = np.asarray(x, dtype=float)
        preventive = self.preventive_rate * x
        return _events(
            self.failure_rate * x,
            preventive if self.takedown else None,
            preventive=preventive,
        )

    def atoms(self, stop: float) -> Atoms:
        return Atoms.none()

    def stages_at(self, x: np.ndarray) -> np.ndarray:
        assert self.fractions is not None, "the unit has no stages"
        return self.fractions[:, None] * self.at(np.atleast_1d(x))[None, :]


class ExponentialCurve:
    """A unit new at 0 with an exponential life and an exponential (or
    instant) repair, and nothing else, in closed form: down with
    probability ``lambda / s (1 - exp(-s t))``, ``s`` the sum of its
    failure and repair rates (``total``; inf for an instant repair), and
    failing at ``lambda`` while it is up, so with ``lambda mu / s t +
    (lambda / s)^2 (1 - exp(-s t))`` expected failures before ``t``. A
    grid sized by its life does not resolve a repair hundreds of times
    shorter, within its first steps.

    One up at 0 with probability ``starts`` alone, and otherwise in a
    repair (``q = 1 - starts``, see ``_starts``), is down with probability
    ``q exp(-s t)`` more, and so expects ``lambda q / s (1 - exp(-s t))``
    fewer failures."""

    period = None

    def __init__(self, life: float, total: float, starts: float = 1.0):
        self.life, self.total = float(life), float(total)
        self.missed = 1.0 - float(starts)
        #: Constant to rounding from here on.
        self.settle = 0.0 if math.isinf(self.total) else 40.0 / self.total

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down (in a repair) at each time
        ``x``, which keeps its digits however small."""
        x = np.asarray(x, dtype=float)
        if math.isinf(self.total):
            return np.zeros(x.shape)
        down = -(self.life / self.total) * np.expm1(-self.total * x)
        return down + self.missed * np.exp(-self.total * x)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change at each time ``x`` (see
        ``_rates.derivative``)."""
        x = np.asarray(x, dtype=float)
        if math.isinf(self.total):
            return np.zeros(x.shape)
        rate = self.missed * self.total - self.life
        return rate * np.exp(-self.total * x)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each time ``x``: at its rate
        while it is up."""
        return self.life * self.at(x)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x``: its
        failures, each repaired (see ``GridCurve.events``)."""
        x = np.asarray(x, dtype=float)
        if math.isinf(self.total):
            return _events(self.life * x)
        share = self.life / self.total
        return _events(
            (self.life - self.life * share) * x
            - share * (share - self.missed) * np.expm1(-self.total * x)
        )

    def atoms(self, stop: float) -> Atoms:
        return Atoms.none()

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times from 0 to ``settle`` between which the curve is smooth
        enough for quadrature: from a twentieth of ``1 / total``, each a
        fifth (in the log) further on."""
        if self.settle == 0.0:
            return np.empty(0)
        first = 0.05 / self.total
        count = int(math.ceil(math.log(self.settle / first) / 0.2))
        times = np.concatenate(
            [[0.0], first * np.exp(0.2 * np.arange(count)), [self.settle]]
        )
        times = times[times <= self.settle]
        return times[(times >= start) & (times <= stop)]


class FixedCycleCurve:
    """A unit whose every life lasts ``life`` and every repair ``repair``
    (0: in no time), and nothing else: first failing at ``first``, and then
    every ``life + repair``, each time for certain. So every failure is at a
    time known exactly (``atoms``), and its state on either side of one too.
    ``horizon`` is the last time it is asked for."""

    settle = 0.0
    later = Later()  # (see ``GridCurve.later``)

    def __init__(
        self, life: float, repair: float, first: float, horizon: float
    ):
        self.repair, self.first = float(repair), float(first)
        self.period = float(life) + self.repair
        self.horizon = float(horizon)

    def _count(self, x: np.ndarray, after: float, at: bool) -> np.ndarray:
        """How many of its failures, or with ``after`` of its repairs' ends
        (that long after them), come before each time ``x``, or with ``at``
        by it."""
        x = np.asarray(x, dtype=float)
        k = np.maximum(np.floor((x - after - self.first) / self.period), 0.0)
        # Rounding in the division: one more or one fewer.
        k = np.maximum(k - 1.0, 0.0)
        for _ in range(3):
            due = (self.first + k * self.period) + after
            k = np.where(due <= x if at else due < x, k + 1.0, k)
        return k

    def _down(self, x: np.ndarray) -> np.ndarray:
        """Whether it is down at each time ``x``: failed by then, and not
        back."""
        return self._count(x, 0.0, True) - self._count(x, self.repair, True)

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self._down(x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return self._down(x)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change between its jumps (see
        ``_rates.derivative``)."""
        return np.zeros(np.shape(x))

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time but for those at exact times, as
        all of them are."""
        return np.zeros(np.shape(x))

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's events before each time ``x``: its failures, each
        repaired (see ``GridCurve.events``)."""
        return _events(self._count(x, 0.0, False))

    def atoms(self, stop: float) -> Atoms:
        """Its failures before ``stop`` (see ``Atoms``)."""
        count = int(self._count(np.array([stop]), 0.0, False)[0])
        times = self.first + np.arange(count) * self.period
        none, sure = np.zeros(count), np.ones(count)
        drop = sure if self.repair > 0.0 else none
        return Atoms(times, sure, none, none, drop, none)

    def knots(self, start: float, stop: float) -> np.ndarray:
        """When it fails, and when it is back, in ``[start, stop]``."""
        fails = self.atoms(np.nextafter(stop, np.inf)).times
        times = np.unique(np.concatenate([fails, fails + self.repair]))
        return times[(times >= start) & (times <= stop)]

    @property
    def exact_times(self) -> np.ndarray:
        """The times it jumps at, in order."""
        return self.knots(0.0, self.horizon)

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """How long it has been down by each time ``x``."""
        x = np.asarray(x, dtype=float)
        back = self._count(x, self.repair, True)
        failed = self.first + back * self.period
        return back * self.repair + np.maximum(x - failed, 0.0)

    #: None of it planned.
    failed_time = downtime

    def leaving(self, at: float, end: float) -> tuple:
        """What comes of the unit put in before the time ``at`` from then on,
        and when the next is put in (see ``GridCurve.leaving``)."""
        since = at / WITHIN
        over = self._count(np.array([since]), self.repair, False)
        fails = self.first + float(over[0]) * self.period
        begin, none, sure = _Sum(0.0), np.zeros(1), np.ones(1)
        lasts = np.array([self.repair])
        failed = Spans([Span(fails, 1.0, begin, begin, none, lasts, sure)])
        leaving = Leaving(
            since,
            [failed] if self.repair > 0.0 else [],
            [],
            failed,
            (np.array([fails]), sure),
            Spans([]),
            float(self.repair > 0.0),
            None,
            False,
        )
        back = fails + self.repair
        return leaving, [PutIn(1.0, back)] if back <= end else []


class ShiftedCurve:
    """A unit on a calendar in its long-run state, ``shift`` into ``curve``
    (one settled into repeating with its ``period``): from new, then far
    enough on for its long-run cycle, and on to the phase of its
    calendar."""

    def __init__(self, curve, shift: float):
        self.curve = curve
        self.shift = float(shift)
        self.period = curve.period
        # It repeats from the start, unless the start is itself one of its
        # scheduled times: that time's events are past, so the first period
        # is not like the later ones, and it repeats from the second.
        self.settle = 0.0
        if self._past().times.size:
            self.settle = float(self.period)

    def _position(self, x) -> np.ndarray:
        """Where ``curve`` is at each time ``x`` (see ``since_block``: the
        first of its scheduled times is ``shift`` before the start)."""
        return since_block(x, -self.shift, self.period)

    def at(self, x: np.ndarray) -> np.ndarray:
        return self.curve.at(self._position(x))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return self.curve.down_at(self._position(x))

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """Its curve's probability of being in a repair, ``shift`` on."""
        return failed_at(self.curve, self._position(x))

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its curve's rate (see ``_rates.derivative``), ``shift`` on."""
        from repyability.rbd._rates import derivative

        return derivative(self.curve, self._position(x), scale)

    def knots(self, start: float, stop: float) -> np.ndarray:
        times = self.curve.knots(start + self.shift, stop + self.shift)
        times = times - self.shift
        return times[(times >= start) & (times <= stop)]

    def breaks(self, start: float, stop: float, of=curve_breaks) -> np.ndarray:
        times = of(self.curve, start + self.shift, stop + self.shift)
        times = times - self.shift
        return times[(times >= start) & (times <= stop)]

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        return self.breaks(start, stop, curve_jumps)

    def grids(self) -> list:
        return [grid.later(-self.shift) for grid in curve_grids(self.curve)]

    def _past(self) -> Atoms:
        """The curve's events at the start itself, which are past (the
        replacement just done, at the phase's 0)."""
        start = float(self._position(0.0))
        atoms = self.curve.atoms(np.nextafter(start, np.inf))
        keep = atoms.times == start
        return Atoms(*(column[keep] for column in atoms))

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x``: the curve's
        from the shift on, less those at the start itself, which are past
        (none before a time that is the start, to rounding)."""
        position = self._position(np.asarray(x, dtype=float))
        begin = float(self._position(0.0))
        later = self.curve.events(position)
        past = self.curve.events(np.array([np.nextafter(begin, np.inf)]))
        return {
            key: np.where(position > begin, later[key] - past[key][0], 0.0)
            for key in later
        }

    def atoms(self, stop: float) -> Atoms:
        start = float(self._position(0.0))
        atoms = self.curve.atoms(float(self._position(stop)))
        keep = atoms.times > start
        kept = [column[keep] for column in atoms]
        kept[0] = kept[0] - self.shift
        return Atoms(*kept)


class TimeChangedCurve:
    """A unit on a duty plan that changes over time, whose repairs and
    tasks take no time: ``curve``, its process in operating time, seen
    through ``plan``'s ``D`` (a ``_duty.PlannedLife``), the operating
    time from 0 to each time on the diagram's clock. Its value at ``x``
    is ``curve``'s at ``D(x)``, and an event at operating time ``y`` falls
    at ``D⁻¹(y)``, the first time ``D`` reaches it: one due as a run ends
    has happened all the while until the next (see ``_own``). The plan's
    times are its breaks, ``D`` bending there. Followed as far as it is
    asked for, with no period."""

    settle = np.inf
    period = None

    def __init__(self, curve, plan):
        self.curve = curve
        self.plan = plan

    def _times(self, start: float, stop: float, of) -> np.ndarray:
        """The plan's times in ``[start, stop]``, and ``of(curve, a, b)``
        (times in operating time) put on the diagram's clock."""
        plan = self.plan
        first, last = plan.operating(np.array([start, stop], dtype=float))
        inner = of(self.curve, first * (1.0 - ROUNDED), last * (1.0 + ROUNDED))
        own = plan._times[(plan._times >= start) & (plan._times <= stop)]
        times = np.unique(np.concatenate([own, plan.inverses(inner)]))
        return times[(times >= start) & (times <= stop)]

    def _own(self, x, counted: bool = False) -> np.ndarray:
        """The operating time at each time ``x``, as ``curve`` is read at it:
        where it is that of one of ``curve``'s events at an exact time (in
        rounding: ``ROUNDED``), as the run before ``x`` ended with it, just
        after the event from the time it falls on; and only past that time,
        for the events before ``x`` (``counted``)."""
        x = np.asarray(x, dtype=float)
        own = np.asarray(self.plan.operating(x), dtype=float)
        if not x.size:
            return own
        last = float(np.max(own)) * (1.0 + 2.0 * ROUNDED)
        # (One at 0 too: the plan may stand still from there.)
        events = np.unique(self.curve.atoms(np.nextafter(last, np.inf)).times)
        if not events.size:
            return own
        k = np.searchsorted(events, own * (1.0 - ROUNDED))
        event = events[np.minimum(k, events.size - 1)]
        falls = self.plan.inverses(event)
        after = np.nextafter(event * (1.0 + ROUNDED), np.inf)
        beside = np.where(
            falls < x if counted else falls <= x,
            after,
            event * (1.0 - ROUNDED),
        )
        return np.where(np.abs(own - event) <= ROUNDED * event, beside, own)

    def at(self, x: np.ndarray) -> np.ndarray:
        return self.curve.at(self._own(x))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return self.curve.down_at(self._own(x))

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        return failed_at(self.curve, self._own(x))

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change: ``curve``'s at ``D(x)`` times ``D``'s slope
        just after ``x``."""
        from repyability.rbd._rates import derivative

        inner = derivative(self.curve, self._own(x), scale)
        return self.plan.share_after(x) * inner

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each ``x``: ``curve``'s at
        ``D(x)`` times ``D``'s slope just after ``x``."""
        return self.plan.share_after(x) * self.curve.intensity(self._own(x))

    def knots(self, start: float, stop: float) -> np.ndarray:
        return self._times(start, stop, lambda c, a, b: c.knots(a, b))

    def breaks(self, start: float, stop: float) -> np.ndarray:
        return self._times(start, stop, curve_breaks)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        return self._times(start, stop, curve_jumps)

    def grids(self) -> list:
        """None: ``D`` bends at the plan's times, so a grid of operating
        time is no grid of the diagram's clock (its knots are all
        breaks)."""
        return []

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        return self.curve.events(self._own(x, counted=True))

    def atoms(self, stop: float) -> Atoms:
        inner = self.curve.atoms(float(self._own(stop, counted=True)))
        return Atoms(self.plan.inverses(inner.times), *inner[1:])


class PlanCurve:
    """A unit replaced at the times of a plan (its spec's
    ``"replace_at"``), and after the last no more, from the first of them on
    (see ``StartedBlockCurve``): ``stretches``, one ``BlockCurve`` of a
    single interval for each stretch from one time to the next (see
    ``_block_replacement.plan_availability``), the ``k``-th from
    ``starts[k]``. The last stretch reaches as far as the curve was asked
    for; past its end the curve holds its value there."""

    #: Replaced no more after its plan's last time, it has no period, and
    #: is followed as far as it is asked for.
    settle = np.inf
    period = None

    def __init__(self, stretches: list, starts):
        self.stretches = stretches
        self.starts = np.asarray(starts, dtype=float)
        self.lengths = np.array([s.interval for s in stretches])
        self.end = float(self.starts[-1] + self.lengths[-1])
        #: Where its stretches start and end.
        self.ends = np.append(self.starts, self.end)
        # Each stretch's events by its end, and all those before it.
        totals = [s.events(np.array([s.interval])) for s in self.stretches]
        self._before = {
            key: np.concatenate(
                [[0.0], np.cumsum([float(t[key][0]) for t in totals])]
            )
            for key in totals[0]
        }

    def _within(self, x: np.ndarray) -> Iterator[Tuple[int, Any, np.ndarray]]:
        """Each stretch, by its place, that some of the times ``x`` fall in:
        which of them do, and how long after its start they are."""
        last = len(self.stretches) - 1
        k = np.clip(np.searchsorted(self.starts, x, side="right") - 1, 0, last)
        for index in np.unique(k):
            inside, stretch = k == index, self.stretches[index]
            ends = [stretch.replace.least, *stretch.ends]
            s = since_start(x[inside], self.starts[index], sorted(ends))
            yield index, inside, np.clip(s, 0.0, self.lengths[index])

    def _each(self, x: np.ndarray, value: Callable) -> np.ndarray:
        """``value(stretch, s, k)`` for the times ``x`` in each stretch,
        ``s`` after its start (short of its end, where the next begins)."""
        x = np.asarray(x, dtype=float)
        out = np.empty(x.shape)
        for index, inside, s in self._within(x):
            s = np.minimum(s, np.nextafter(self.lengths[index], 0.0))
            out[inside] = value(self.stretches[index], s, index)
        return out

    def at(self, x: np.ndarray) -> np.ndarray:
        return self._each(x, lambda stretch, s, _: stretch.at(s))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return self._each(x, lambda stretch, s, _: stretch.down_at(s))

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """Each stretch's probability of being in a repair."""
        return self._each(x, lambda stretch, s, _: stretch.failed_at(s))

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Each stretch's rate of change (see ``BlockCurve.derivative``)."""
        return self._each(
            x, lambda stretch, s, _: stretch.derivative(s, scale)
        )

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x`` (see
        ``GridCurve.events``): those of the stretches before its own, and
        its own stretch's up to it (the replacement at a time of the plan
        is its stretch's first event, counted after that time)."""
        x = np.minimum(np.asarray(x, dtype=float), self.end)
        out = {key: np.empty(x.shape) for key in self._before}
        for index, inside, s in self._within(x):
            own = self.stretches[index].events(s)
            for key, before in self._before.items():
                out[key][inside] = before[index] + own[key]
        return out

    def atoms(self, stop: float) -> Atoms:
        """The replacements at the plan's times before ``stop`` (see
        ``Atoms``)."""
        parts = [
            Atoms(own.times + start, *own[1:])
            for own, start in (
                (stretch.atoms(min(stop - start, stretch.interval)), start)
                for stretch, start in zip(self.stretches, self.starts)
                if start < stop
            )
        ]
        if not parts:
            return Atoms.none()
        return Atoms(*(np.concatenate(column) for column in zip(*parts)))

    def _joined(
        self, start: float, stop: float, times_of, own=()
    ) -> np.ndarray:
        """``times_of(stretch, a, b)`` of each stretch within ``[start,
        stop]``, with its ``own`` times."""
        parts = [np.asarray(own, dtype=float)]
        for stretch, begin in zip(self.stretches, self.starts):
            a = max(start - begin, 0.0)
            b = min(stop - begin, stretch.interval)
            if a <= b:
                parts.append(times_of(stretch, a, b) + begin)
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]

    def knots(self, start: float, stop: float) -> np.ndarray:
        return self._joined(
            start, stop, lambda curve, a, b: curve.knots(a, b), self.ends
        )

    def breaks(self, start: float, stop: float) -> np.ndarray:
        return self._joined(start, stop, curve_breaks, self.ends)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        return self._joined(start, stop, curve_jumps)

    def grids(self) -> list:
        """Each stretch's grid, to its end (see ``curve_grids``), the
        earliest last (``_rates.differences`` takes the last that
        applies)."""
        ends = self.starts + self.lengths
        return [
            (stretch.step, float(end))
            for stretch, end in zip(self.stretches[::-1], ends[::-1])
        ]


def integrated(curve) -> bool:
    """Whether ``curve`` integrates its own downtime (its ``downtime`` and
    ``failed_time``, #685): one on a grid, one of fixed cycles, one that stays
    as it is, a mixture of such, one of a unit back at a known time, or one of
    a unit that an upgrade keeps in service."""
    if isinstance(curve, MixedCurve):
        return all(integrated(part) for _, part in curve.parts)
    if isinstance(curve, BackCurve):
        return integrated(curve.tail)
    own = GridCurve, FixedCycleCurve, SteadyCurve, KeptCurve
    return isinstance(curve, own)


class MixedCurve:
    """A unit's curve from a start whose state is known only by its
    probabilities (at an upgrade, or for a component called on at 0 that
    may not start, see ``_starts``): ``parts``, ``(weight, curve)``, each
    the unit's curve from one of the states it may be in, weighted by the
    chance of that state (the weights add up to 1); and ``action``,
    ``(probability, planned, drop)``, a preventive action at the start
    (the replacement at an upgrade, see ``_curves._upgraded_curve``) with
    that probability, a planned outage with probability ``planned``,
    which takes ``drop`` off its point availability there; and
    ``swaps``, ``(time, probability)``, replacements later on that take
    nothing down (a unit off line for its test at an upgrade, replaced
    once the test is over; ``time`` a fixed time, or what is left of a
    test of varying length, with its ``cdf``)."""

    def __init__(self, parts: list, action=(0.0, 0.0, 0.0), swaps=()):
        from repyability.rbd._curves import _settling

        self.parts = [(float(w), curve) for w, curve in parts if w > 0.0]
        self.action = tuple(float(v) for v in action)
        self.swaps = [
            (t if hasattr(t, "cdf") else float(t), float(p))
            for t, p in swaps
            if p > 0.0
        ]
        # Settled once every part has, repeating as they do (a tested
        # unit's parts every test interval).
        self.settle, self.period = _settling(c for _, c in self.parts)

    def _sum(self, value: Callable) -> np.ndarray:
        out = np.zeros(1)
        for w, curve in self.parts:
            out = out + w * np.asarray(value(curve), dtype=float)
        return out

    def at(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.clip(self._sum(lambda curve: curve.at(x)), 0.0, 1.0)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its parts' probabilities of being down, weighted."""
        x = np.asarray(x, dtype=float)
        return np.clip(self._sum(lambda curve: curve.down_at(x)), 0.0, 1.0)

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return self._sum(lambda curve: failed_at(curve, x))

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """Its parts' expected time down before each ``x``, weighted
        (where each integrates its own, see ``integrated``)."""
        return self._sum(lambda curve: curve.downtime(x))

    def failed_time(self, x: np.ndarray) -> np.ndarray:
        """Its parts' expected time in a repair (see ``downtime``)."""
        return self._sum(lambda curve: curve.failed_time(x))

    def stages_at(self, x: np.ndarray) -> np.ndarray:
        """Its parts' probabilities of being up and in each stage of a
        unit that degrades (one row per stage), weighted."""
        return self._sum(lambda curve: curve.stages_at(x))

    def soon(self, t: np.ndarray) -> np.ndarray:
        """Its parts' rates just after 0, weighted (see ``_rates.soon``)."""
        from repyability.rbd._rates import soon

        return self._sum(lambda curve: soon(curve, t, float(t.max()) * 1e40))

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        from repyability.rbd._rates import derivative

        x = np.asarray(x, dtype=float)
        return self._sum(lambda curve: derivative(curve, x, scale))

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its parts' failures per unit of time at each ``x``, weighted."""
        return self._sum(lambda curve: curve.intensity(x))

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The parts' expected events before each ``x``, weighted, and the
        action at the start for each ``x`` after it."""
        x = np.asarray(x, dtype=float)
        each = [(w, curve.events(x)) for w, curve in self.parts]
        out = {key: sum(w * own[key] for w, own in each) for key in each[0][1]}
        probability, planned, _ = self.action
        after = (x > 0.0).astype(float)
        out["preventive"] = out["preventive"] + probability * after
        out["planned"] = out["planned"] + planned * after
        for time, chance in self.swaps:
            if hasattr(time, "cdf"):
                over = np.where(x > 0.0, time.cdf(np.maximum(x, 0.0)), 0.0)
            else:
                over = x > time
            out["preventive"] = out["preventive"] + chance * over
        return out

    def atoms(self, stop: float) -> Atoms:
        """The parts' events at exact times, weighted, and the action."""
        parts = []
        for w, curve in self.parts:
            own = curve.atoms(stop)
            parts.append(Atoms(own.times, *(w * column for column in own[1:])))
        probability, planned, drop = self.action
        if probability > 0.0 and stop > 0.0:
            parts.insert(
                0,
                Atoms(
                    np.zeros(1),
                    np.zeros(1),
                    np.array([planned]),
                    np.array([probability]),
                    np.array([drop]),
                    np.zeros(1),
                ),
            )
        for time, chance in self.swaps:
            # A test of varying length ends at no exact time.
            if not hasattr(time, "cdf") and time < stop:
                none = np.zeros(1)
                parts.append(
                    Atoms(
                        np.array([time]),
                        none,
                        none,
                        np.array([chance]),
                        none,
                        none,
                    )
                )
        merged = Atoms(*(np.concatenate(c) for c in zip(*parts)))
        order = np.argsort(merged.times, kind="stable")
        return Atoms(*(column[order] for column in merged))

    def knots(self, start: float, stop: float) -> np.ndarray:
        return np.unique(
            np.concatenate(
                [curve.knots(start, stop) for _, curve in self.parts]
            )
        )

    def breaks(self, start: float, stop: float, of=curve_breaks) -> np.ndarray:
        return np.unique(
            np.concatenate([of(curve, start, stop) for _, curve in self.parts])
        )

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        return self.breaks(start, stop, curve_jumps)

    def grids(self) -> list:
        return [grid for _, curve in self.parts for grid in curve_grids(curve)]


class OffLine:
    """``curve``, a unit's from a start at which it is off line for a
    test until ``until``: its downtime before then is planned, not
    unplanned (see ``failed_at``); all else is ``curve``'s. ``until`` is
    a fixed time, or what is left of a test of varying length (with its
    ``sf``), whose chance of not being over yet is planned."""

    def __init__(self, curve, until):
        self.curve = curve
        self.until = until if hasattr(until, "sf") else float(until)

    def __getattr__(self, name):
        return getattr(self.curve, name)

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if hasattr(self.until, "sf"):
            testing = self.until.sf(np.maximum(x, 0.0))
            return np.maximum(failed_at(self.curve, x) - testing, 0.0)
        return np.where(x < self.until, 0.0, failed_at(self.curve, x))


class SwitchedCurve(MixedCurve):
    """A unit's curve as ``plain``'s, less ``old``'s plus ``new``'s: the
    units put into service from a time on with another life (an upgrade
    that keeps the unit in service, see ``_curves._kept_tested_curve``),
    ``old`` and ``new`` the same starts' curves with the old life and
    the new. The curves are linear in their starts, so the sum is
    exact; to the same life, ``old`` and ``new`` are the same and
    ``plain`` is left. ``weight`` scales ``old`` and ``new``: curves from
    starts made to add up to 1 (see ``_hidden_tests._Starts``)."""

    def __init__(self, plain, old, new, weight: float = 1.0):
        w = float(weight)
        super().__init__([(1.0, plain), (w, old), (w, new)])
        # (Their sum, but for the sign of one.)
        self.parts = [(1.0, plain), (-w, old), (w, new)]

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        return np.clip(super().failed_at(x), 0.0, 1.0)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """``plain``'s failures per unit of time at each ``x``, less
        ``old``'s plus ``new``'s."""
        return np.maximum(super().intensity(x), 0.0)


class StartedBlockCurve:
    """A unit under block replacement: ``head``, its own curve, from new or
    from a state, up to its first block time, ``length`` after the start, and
    then ``tail``, the block-replacement curve from there (a ``BlockCurve``
    after the head, see ``_block_replacement.BlockHead``, or the ``PlanCurve``
    of the times it is replaced at); or a unit upgraded at a time, and its
    curve from then."""

    def __init__(self, head, tail, length: float):
        self.head = head
        self.tail = tail
        self.length = float(length)
        #: When the tail's clock starts: a plan's times are its own.
        self.shift = 0.0 if isinstance(tail, PlanCurve) else self.length
        self.settle = self.shift + tail.settle
        self.period = tail.period
        #: How far the tail's jumps are known, and those (``_own_jumps``).
        self._jumps = -1.0, np.empty(0)

    def _since(self, x: np.ndarray) -> np.ndarray:
        """How long after the tail's start each time ``x`` is: before, at or
        after each time at which its units go down together (its block
        times), or can first be back if what began then takes a time,
        or at which it may jump, as ``x`` is before, at or after that time
        here, as ``atoms`` and ``may_jump`` give it (the difference, rounded,
        may not be)."""
        if not isinstance(self.tail, BlockCurve):
            return since_start(x, self.shift, self._own_jumps(x))
        since = since_start(x, self.shift, self.tail.ends)
        blocks, takes = (self.length, self.tail.interval), self.tail.replace
        if takes.least:
            own, at = _nearest_block(since - takes.least, *blocks)
            own, at = own + takes.least, at + takes.least
            since = _beside(since, own, x, at)
        own, at = _nearest_block(since, *blocks)
        return _beside(since, own, x, at)

    def _own_jumps(self, x: np.ndarray) -> np.ndarray:
        """When the tail may jump, by the last of the times ``x``, on its own
        clock and in order (none are needed where the two are one)."""
        last = float(np.max(x, initial=0.0)) - self.shift
        if not self.shift or last < 0.0:
            return np.empty(0)
        to, times = self._jumps
        if last > to:
            to = just_after(just_after(last))
            times = np.unique(curve_jumps(self.tail, 0.0, to))
            self._jumps = to, times
        return times

    def _here(self, own: np.ndarray) -> np.ndarray:
        """When ``own``, times at which something happens to the tail, are on
        this curve's clock."""
        times = self.shift + own
        if isinstance(self.tail, BlockCurve):
            # Those of its block times, and those the least that what begins
            # then takes after them.
            for after in (self.tail.replace.least, 0.0):
                block, here = _nearest_block(
                    own - after, self.length, self.tail.interval
                )
                times = np.where(block + after == own, here + after, times)
        return times

    def _each(self, x: np.ndarray, value: Callable, rate=False) -> np.ndarray:
        """``value(curve, s)`` for the times ``x``: of the head before its
        end, and of the tail from it, ``s`` after its start (for a ``rate``,
        at each of the tail's breaks, at which it may jump, that ``x`` is
        at here)."""
        x = np.asarray(x, dtype=float)
        before = x < self.length
        out = np.empty(x.shape)
        if before.any():
            out[before] = value(self.head, x[before])
        if (~before).any():
            later = x[~before]
            since = self._since(later)
            if rate and self.shift and not isinstance(self.tail, BlockCurve):
                last = just_after(float(np.max(since)))
                own = np.unique(curve_breaks(self.tail, 0.0, last))
                # (One so soon after its start is no other time than that.)
                own = own[self.shift + own > just_after(self.shift)]
                if own.size:
                    since = _among(since, own, later, self.shift + own)
            out[~before] = value(self.tail, since)
        return out

    def at(self, x: np.ndarray) -> np.ndarray:
        return self._each(x, lambda curve, s: curve.at(s))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return self._each(x, lambda curve, s: curve.down_at(s))

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """The head's probability of being in a repair before its end and
        the tail's from it."""
        return self._each(x, failed_at)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """The head's rate before its end and the tail's from it (see
        ``_rates.derivative``)."""
        from repyability.rbd._rates import derivative

        return self._each(
            x, lambda curve, s: derivative(curve, s, scale), rate=True
        )

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The head's failures per unit of time before its end and the
        tail's from it."""
        return self._each(x, lambda curve, s: curve.intensity(s), rate=True)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x``: the head's,
        to its end, and the tail's after it."""
        x = np.asarray(x, dtype=float)
        head = self.head.events(np.minimum(x, self.length))
        after = x > self.length
        if not after.any():
            return head
        tail = self.tail.events(np.maximum(self._since(x), 0.0))
        return {
            key: head[key] + np.where(after, tail[key], 0.0) for key in head
        }

    def atoms(self, stop: float) -> Atoms:
        head = self.head.atoms(min(stop, self.length))
        if stop <= self.length:
            return head
        tail = self.tail.atoms(float(self._since(np.array(stop))))
        return Atoms(
            np.concatenate([head.times, self._here(tail.times)]),
            *(
                np.concatenate([mine, theirs])
                for mine, theirs in zip(head[1:], tail[1:])
            ),
        )

    def knots(self, start: float, stop: float) -> np.ndarray:
        return self._joined(
            start,
            stop,
            lambda curve, a, b: curve.knots(a, b),
            [self.length],
        )

    def breaks(self, start: float, stop: float) -> np.ndarray:
        return self._joined(start, stop, curve_breaks, [self.length])

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        # (Block times are the tail's to give; an upgrade is not.)
        blocks = isinstance(self.tail, (BlockCurve, PlanCurve))
        own = [] if blocks else [self.length]
        return self._joined(start, stop, curve_jumps, own)

    def _joined(self, start: float, stop: float, times_of, own) -> np.ndarray:
        """``times_of(curve, start, stop)`` of the head to its end and of
        the tail after it, with the times ``own``."""
        parts = [own, times_of(self.head, start, min(stop, self.length))]
        if stop >= self.length:
            later = times_of(
                self.tail,
                max(start, self.length) - self.shift,
                stop - self.shift,
            )
            parts.append(self._dated(later))
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop)]

    def _dated(self, later: np.ndarray) -> np.ndarray:
        """When the times ``later`` on the tail's clock are: a block time, or
        one at which what begins then can first be over, on the date that
        ``_since`` has it at."""
        times = later + self.shift
        if not isinstance(self.tail, BlockCurve):
            return times
        blocks = self.length, self.tail.interval
        for takes in (0.0, self.tail.replace.least):
            own, at = _nearest_block(later - takes, *blocks)
            due = np.isclose(later, own + takes, rtol=ROUNDED, atol=0.0)
            times = np.where(due, at + takes, times)
        return times

    def grids(self) -> list:
        head = [
            grid._replace(until=min(grid.until, self.length))
            for grid in curve_grids(self.head)
        ]
        return head + [
            grid.later(self.shift) for grid in curve_grids(self.tail)
        ]


class BackCurve(StartedBlockCurve):
    """A unit down at 0 for a time that is known, ``length`` more, and new
    from then on: ``tail``, a new unit's curve. It is down for its
    maintenance if ``planned``, else in a repair; or (not ``down``) for what
    is counted elsewhere, and not here."""

    def __init__(
        self, tail, length: float, planned: bool = False, down: bool = True
    ):
        #: How likely it is to be down until then, and for a repair.
        self.first = float(down), float(down and not planned)
        super().__init__(
            SteadyCurve(self.first[0], failed=self.first[1]), tail, length
        )

    @cached_property
    def exact_times(self) -> np.ndarray:
        """When it is back, and then the new unit's (see ``GridCurve``)."""
        return np.append(self.length, self._here(self.tail.exact_times))

    def _since(self, x: np.ndarray) -> np.ndarray:
        """How long after it is back each time ``x`` is: before, at or after
        each of the new unit's ``exact_times`` as ``x`` is."""
        since = np.asarray(x - self.shift, dtype=float)
        own = self.tail.exact_times
        return _among(since, own, x, self._here(own)) if own.size else since

    def atoms(self, stop: float) -> Atoms:
        """The new unit's; one that is dead on arrival comes so among the
        units put into service at that time (``arriving``)."""
        found = super().atoms(stop)
        back = found.times == self.length
        return found._replace(
            failure=np.where(back, 0.0, found.failure),
            arriving=np.where(back, found.failure, 0.0) + found.arriving,
        )

    def stages_at(self, x: np.ndarray) -> np.ndarray:
        """The probability that it is up and in each of its stages at each
        time ``x`` (see ``GridCurve.stages_at``): in none until it is
        back."""
        since = self._since(np.asarray(x, dtype=float))
        stages = self.tail.stages_at(np.maximum(since, 0.0))
        return np.where(since >= 0.0, stages, 0.0)

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``down_at`` from 0 to each ``x``."""
        since = np.maximum(x - self.length, 0.0)
        first = self.first[0] * np.minimum(x, self.length)
        return first + self.tail.downtime(since)

    def failed_time(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``failed_at`` from 0 to each ``x``."""
        since = np.maximum(x - self.length, 0.0)
        first = self.first[1] * np.minimum(x, self.length)
        return first + self.tail.failed_time(since)


class _Leavers(MixedCurve):
    """What a component is down for from a time on: ``parts``, ``(chance,
    curve)``, the units put in before it as they leave
    (``_kept_in_service.Leaving``), and each that may be the first put in from
    then on, not down before it is (``BackCurve``). (It is up unless it is
    down for one of them.)"""

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)


class KeptCurve(StartedBlockCurve):
    """A unit that an upgrade keeps in service: ``head``, its curve up to the
    time ``length`` of that, and from then on ``parts``, on the same clock
    (see ``_Leavers``)."""

    def __init__(self, head, parts: list, length: float):
        super().__init__(head, _Leavers(parts), length)
        self.shift = 0.0
        self.settle = self.tail.settle

    def _since(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float)

    @cached_property
    def exact_times(self) -> np.ndarray:
        """The times at which it may jump, or its events be counted, for many
        units at once, in order (see ``GridCurve``)."""
        atoms = self.atoms(np.inf).times
        return np.unique(np.append(self.may_jump(0.0, np.inf), atoms))

    def soon(self, t: np.ndarray) -> np.ndarray:
        """Its rate just after 0 (see ``_rates.soon``)."""
        from repyability.rbd._rates import soon

        return soon(self.head, t, float(t.max()) * 1e40)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        # (The upgrade is not one of them: the unit in service is kept.)
        return self._joined(start, stop, curve_jumps, [])

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``down_at`` from 0 to each ``x``."""
        return self._total(x, lambda curve, s: curve.downtime(s))

    def failed_time(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``failed_at`` from 0 to each ``x``."""
        return self._total(x, lambda curve, s: curve.failed_time(s))

    def _total(self, x: np.ndarray, value: Callable) -> np.ndarray:
        """``value``, the head's up to its end and the tail's since."""
        x = np.asarray(x, dtype=float)
        first = value(self.head, np.minimum(x, self.length))
        since = value(self.tail, np.maximum(x, self.length))
        return first + np.where(x > self.length, since, 0.0)


class SystemCurve:
    """A nested RBD's point availability: its structure function at its
    own nodes' point availabilities, which settle at ``settle`` into a
    constant (``period`` None) or repeating with ``period``."""

    def __init__(self, rbd, curves: dict, settle: float, period):
        self.rbd = rbd
        self.curves = curves
        self.settle = settle
        self.period = period

    def at(self, x: np.ndarray) -> np.ndarray:
        from . import _curves

        return _curves._curves_at(self.rbd, self.curves, x, set(), set(), "p")

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its structure function's failing, at its own nodes'
        probabilities of being down."""
        from . import _curves

        x = np.asarray(x, dtype=float)
        return _curves._curves_down_at(self.rbd, self.curves, x, set(), set())

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """The nested RBD's probability of being down unplanned at each time
        ``x``: its structure over its nodes' probabilities of having failed
        (see ``_unplanned``)."""
        from . import _unplanned

        return _unplanned.system_failed_at(
            self.rbd, self.curves, np.asarray(x, dtype=float), set(), set()
        )

    def soon(self, t: np.ndarray) -> np.ndarray:
        """Its nodes' rates just after 0 (see ``_rates.soon``), each times
        its importance then."""
        from repyability.rbd._rates import soon

        from . import _windows

        down = {node: c.down_at(t) for node, c in self.curves.items()}
        importance = self.rbd._importances(
            *_windows._filled_pair(self.rbd, down, len(t), set(), set())
        )[0]
        scale = float(t.max()) * 1e40
        return sum(
            (
                importance[n] * soon(c, t, scale)
                for n, c in self.curves.items()
            ),
            np.zeros(len(t)),
        )

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change at each ``x``: each of its nodes' (see
        ``_rates.derivative``) times that node's Birnbaum importance there,
        the system being multilinear in its nodes' availabilities (see
        ``_rates``)."""
        from repyability.rbd._rates import derivative

        from . import _windows

        down = {node: c.down_at(x) for node, c in self.curves.items()}
        importance = self.rbd._importances(
            *_windows._filled_pair(self.rbd, down, len(x), set(), set())
        )[0]
        out = np.zeros(len(x))
        for node, curve in self.curves.items():
            out += importance[node] * derivative(curve, x, scale)
        return out

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The nested RBD's failures per unit of time at each time ``x``
        (see ``_windows._failing``)."""
        from . import _windows

        return _windows._failing(self.rbd, self.curves, x)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The nested RBD's expected failures and planned outages before
        each time ``x`` (see ``RepairableRBD._window_counts``), as the
        simulation counts them for the node: its planned outages are its
        preventive actions, its failures its corrective ones, and it has
        no tests (its own components' maintenance is not this RBD's to
        count)."""
        from . import _windows

        counts = _windows._window_counts(
            self.rbd,
            self.curves,
            np.asarray(x, dtype=float),
            set(),
            set(),
            down=False,
        )
        return _events(
            counts["failures"], counts["planned"], preventive=counts["planned"]
        )

    def atoms(self, stop: float) -> Atoms:
        """The nested RBD's failures and planned outages at exact times
        before ``stop`` (see ``RepairableRBD._atom_groups``)."""
        from . import _windows

        return _windows._system_atoms(self.rbd, self.curves, stop)

    def knots(self, start: float, stop: float) -> np.ndarray:
        parts = [curve.knots(start, stop) for curve in self.curves.values()]
        return np.concatenate(parts) if parts else np.array([start])

    def breaks(self, start: float, stop: float, of=curve_breaks) -> np.ndarray:
        parts = [of(curve, start, stop) for curve in self.curves.values()]
        return np.concatenate(parts) if parts else np.array([start])

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        return self.breaks(start, stop, curve_jumps)

    def grids(self) -> list:
        return [
            g for curve in self.curves.values() for g in curve_grids(curve)
        ]
