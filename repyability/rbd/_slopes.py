"""How a value moves with a number it was given (a lever): the one way every
class's ``parameter_sensitivity`` takes a slope.

``settled_slope`` differences the value either side of the lever's own at a
step, at a quarter of it, and so on, and extrapolates to a step of 0 until
the slopes agree, so that no one step has to suit every lever. A share of a
lever fixed beforehand is too large a step for some (a shape's effect on a
rare failure, a test interval that moves the 50th test past the time asked)
and too small for others (what it differences is the rounding of a
probability near 1, or the error of a curve worked out on a grid).

Where the system can be taken apart, what is differenced is the element the
lever belongs to alone: the system's slope is then the element's importance
times the slope of its own probability of working or of having failed,
whichever is the smaller and so keeps its digits
(``_sensitivity._element_slopes``).
"""

import math
import warnings
from typing import Any, Callable, List, Mapping, Optional, Tuple

import numpy as np

from repyability.utils.checks import is_number
from repyability.utils.wrappers import outside_level

from ._model_utils import NoSlope, nudging

#: The first step either way, as a share of the lever's size, how many times
#: smaller each next one is, and how many there are at most.
FIRST_STEP, SMALLER, MOST_STEPS = 1e-2, 4.0, 8
#: A slope has settled once it is known to within this share of itself.
SETTLED = 1e-3
#: How far a value's own error moves with a lever at most, as a share of the
#: value for a change of the lever by the whole of its size: that of its
#: rounding, and that of a grid which follows the lever (the time of a
#: replacement, say). A slope of no more is none.
ROUNDING, ON_ITS_GRID = 1e-12, 1e-5
#: The same of a value that is next to nothing, whatever the value: the best
#: that can be had of one worked out beside others far larger.
NOTHING = 1e-15


def first_step(rel_step: Optional[float]) -> float:
    """The ``rel_step`` of a ``parameter_sensitivity``, checked: the first
    step, as a share of each lever's size (``FIRST_STEP`` for None)."""
    if rel_step is None:
        return FIRST_STEP
    if not (is_number(rel_step) and 0.0 < float(rel_step) < 0.5):
        raise ValueError(
            f"rel_step must be a number in (0, 0.5), got {rel_step!r}."
        )
    return float(rel_step)


def size_of(
    value: float, scale: Optional[float], bounds, whole: float = 1.0
) -> float:
    """What a step of a lever is a share of: its ``scale`` (its value, or 1
    for the log of a time), and for one at 0, which has no size of its own,
    the end of its range, or ``whole`` where that has none."""
    most = bounds[1]
    return abs(scale or value) or (most if math.isfinite(most) else whole)


def settled_slope(
    at: Callable[[Any], Optional[np.ndarray]],
    value,
    size,
    base,
    first: float = FIRST_STEP,
    least: float = ROUNDING,
) -> np.ndarray:
    """The slope at ``value`` of ``at(v)``: values that are ``base`` at
    ``value`` itself, None where ``v`` is not a valid value of the lever
    (nan where it is not for some of them). ``first`` is the first step, as a
    share of the lever's ``size``, and ``least`` how far the values' own
    error may move with it (``ROUNDING`` or ``ON_ITS_GRID``); ``value`` and
    ``size`` may be arrays, a lever for each.

    By Ridders' method: differences at a step, at a quarter of it, and so on,
    extrapolated to a step of 0; central ones, or one-sided where one side is
    not valid. The differences are of the value's log, where it has one: a
    rare failure's probability goes as a high power of its life's numbers,
    which only small steps would follow.

    A slope's error is taken to be how far its extrapolation moved from the
    two slopes it is made of, or how far the slopes from the left and from
    the right stay from it as the step shrinks, whichever is more. Each of
    the values keeps its surest slope, until that has settled, or is sure
    enough to give and no surer by a smaller step: that differences the
    value's own error. One that is not sure enough goes on to the smallest
    step, as the value may jump on the way or turn a corner, as where a test
    moves past the time asked, and only a smaller step yet not reach it. One
    that is not sure in the end is nan: a jump at the very point leaves no
    slope there.

    C. J. F. Ridders, "Accurate computation of F'(x) and F'(x) F''(x)",
    Advances in Engineering Software 4(2), 1982."""
    slope, doubt = _surest_slope(at, value, size, base, first, least)
    return np.where(doubt <= NOTHING, slope, np.nan)


def _surest_slope(
    at, value, size, base, first, least
) -> Tuple[np.ndarray, np.ndarray]:
    """The slopes that ``settled_slope`` finds, and the doubt left in each: 0
    for one that has settled, or else how far its error is for a change of
    the lever by the whole of its size."""
    base = np.asarray(base, dtype=float)
    size = np.asarray(size, dtype=float)
    whole = abs(base)

    def rate(step):
        """How far the values move by ``step``, per unit of it."""
        with nudging():
            try:
                found = at(value + step)
            except NoSlope:
                found = None
        if found is None:
            return np.full(base.shape, np.nan)
        with np.errstate(all="ignore"):
            found = np.asarray(found, dtype=float)
            logs = base * np.log(found / base)
            positive = (base > 0.0) & (found > 0.0)
            out = np.where(positive, logs, found - base) / step
        return np.where(np.isfinite(out), out, np.nan)

    def sides(k):
        """The slopes by the ``k``th step up and down, and how far the
        values move by it."""
        h = first * size / SMALLER**k
        up, down = rate(h), rate(-h)
        return up, down, h * np.fmax(abs(up), abs(down))

    slope, error = np.full(base.shape, np.nan), np.full(base.shape, np.inf)
    done, jumped = np.zeros(base.shape, bool), np.ones(base.shape, bool)
    coarser: List[np.ndarray] = []
    was_two = was_turn = was_moved = blurred = np.zeros(base.shape)
    for k in range(MOST_STEPS):
        up, down, moved = sides(k)
        two = np.isfinite(up) & np.isfinite(down)
        turn = np.where(two, up - down, 0.0)
        # What is left at no step at all of how far the two sides differ.
        bend = abs(SMALLER * turn - was_turn) / (SMALLER - 1.0)
        finer = [np.where(two, (up + down) / 2.0, np.fmax(up, down))]
        surer = np.zeros(base.shape, bool)
        for j, coarse in enumerate(coarser):
            coarse = np.where(two == was_two, coarse, np.nan)
            # A central difference is off by powers of the step squared.
            power = SMALLER ** (np.where(two, 2, 1) * (j + 1))
            finer.append(finer[j] + (finer[j] - coarse) / (power - 1.0))
            off = np.maximum(abs(finer[-1] - finer[j]), bend / 2.0)
            off = np.maximum(abs(finer[-1] - coarse), off)
            better = ~done & (off < error)
            slope = np.where(better, finer[-1], slope)
            error = np.where(better, off, error)
            surer |= better
        if k == 0:
            done = moved <= least * first * whole
            slope, error = np.where(done, 0.0, slope), np.where(done, 0, error)
        # A value moves less by a smaller step, but over a jump, which was
        # in the slopes by the steps before, and may not have shown there.
        jumps = ~(moved <= was_moved / 2.0)
        before = first * size * SMALLER ** (1 - k)
        error = np.where(jumps & ~done, np.fmax(error, moved / before), error)
        # One that all at once stands still moved over a jump, or, where it
        # had moved by no more than its last digits, has none left to move.
        stands = (moved < was_moved / 1e3) & (was_moved < ON_ITS_GRID * whole)
        blurred = np.fmax(blurred, np.where(stands, was_moved / before, 0.0))
        stuck = (two == was_two) & ~(surer | jumps | jumped)
        stuck &= error * size <= ON_ITS_GRID * whole
        done |= (error <= SETTLED * abs(slope)) | stuck
        if k == 1 and (jumps & ~done).any():
            # By the last step too: a jump at the very point.
            done |= jumps & (sides(MOST_STEPS - 1)[2] > moved / 2.0)
        if done.all():
            break
        coarser, was_two, was_turn = finer, two, turn
        was_moved, jumped = moved, jumps
    none = (abs(slope) <= error) | (abs(slope) * size <= least * whole)
    error = np.where(none, np.fmax(error, blurred), error)
    known = error <= SETTLED * abs(slope)
    known |= error * size <= ON_ITS_GRID * whole
    return np.where(none, 0.0, slope), np.where(known, 0.0, error * size)


def slopes_at(
    at: Callable[[Any, Any], Optional[np.ndarray]],
    value: float,
    size: float,
    base,
    first: float = FIRST_STEP,
    least: float = ROUNDING,
) -> np.ndarray:
    """``settled_slope`` of the values of a curve at several times:
    ``at(v, which)`` gives those at the times ``which`` (an index of them,
    ``...`` for all), worked out with no other time asked for.

    A curve is followed as far as the last time asked for, so a small chance
    long before it carries the rounding of the far larger ones after it. By
    the second step that may be a tenth of what a slope is known to for one
    a billionth of the largest: those are asked for by themselves. So, again,
    are the times whose slopes do not settle, without those whose do, until
    no more settle."""

    def surest(which, base):
        return _surest_slope(
            lambda v: at(v, which), value, size, base, first, least
        )

    base = np.asarray(base, dtype=float)
    slope, doubt = np.full(base.shape, np.nan), np.full(base.shape, np.inf)
    large, left = abs(base), np.ones(base.shape, bool)
    small = float(np.finfo(float).eps) * SMALLER / first / (SETTLED / 10.0)
    small = min(small, 1e-3)
    while left.any():
        apart = (0.0 < large) & (large < small * large[left].max())
        asked, left = left & ~apart, left & apart
        while asked.any():
            if asked.all():
                found, still = surest(..., base)
            else:
                found, still = surest(asked, at(value, asked))
            surer = still < doubt[asked]
            slope[asked] = np.where(surer, found, slope[asked])
            doubt[asked] = np.where(surer, still, doubt[asked])
            if (still > 0.0).all():
                break
            asked = asked & (doubt > 0.0)
    return np.where(doubt <= NOTHING, slope, np.nan)


def warn_undefined(report: Mapping, times=None, name: str = "x") -> None:
    """One warning for a ``report`` of slopes, ``{key: {lever: slope}}``,
    that names each lever whose slope is nan, with the ``times`` it is so at
    (called ``name``; None for values that are at no time)."""
    lost = []
    for key, slopes in report.items():
        for lever, slope in slopes.items():
            nowhere = np.isnan(slope)
            if not np.any(nowhere):
                continue
            whose = "" if key is None else f" of {key!r}"
            when = (
                ""
                if times is None
                else f" at {name} = {np.asarray(times)[nowhere].tolist()}"
            )
            lost.append(f"{lever!r}{whose}{when}")
    if not lost:
        return
    why = (
        "as where an event falls at the very end of the window or of a "
        "phase, or a calendar is shared with others."
        if times is None
        else "as where a test, a replacement or a phase falls at that very "
        "time and any change moves it past (ask a little before or after "
        "it), or the value is so small that its last digits hide how far it "
        "moves."
    )
    warnings.warn(
        f"There is no slope in {', '.join(lost)}, given as nan: smaller and "
        f"smaller changes do not settle on one, {why} Or no value can be "
        "worked out with it changed at all (with one more unit on standby, "
        "say). tornado() says what a change of a size you choose does.",
        stacklevel=outside_level(),
    )
