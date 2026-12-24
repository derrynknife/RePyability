"""A time (a life, or a repair) as phases a Markov chain can carry.

A chain's states hold no clock, so a time that is not exponential is
written as phases: the time passes through them in turn, leaves each at
its rate, and on leaving one either ends (with that phase's probability)
or goes on to the next. An exponential time is one phase that always
ends, and an Erlang of ``k`` is ``k`` phases of one rate, ending from the
last: both are exact, and so is a delay of such phases and then a repair
of them.

Any other time is approximated by a mixture of Erlangs (Tijms's): on a
grid of ages ``0 = a_0 < a_1 < ...``, phase ``j`` stands for the ages in
``(a_{j-1}, a_j]``. It ends the time with the probability that one that
reaches ``a_{j-1}`` ends by ``a_j``, and lasts, on average, as long as
such a time spends between the two. So on any grid the phases' time has
the mean of the time itself, and where the time ends at a constant rate
they follow it exactly. Elsewhere their time is within a step or so of
the time itself: as the grid is refined it converges to it, with an error
in a probability that is a series in the step's size. That is what lets a
few levels be extrapolated (``converged``).

The grid's steps are a ``level``th of its ``size`` up to that age, and
that share of the age beyond, so that a long tail takes a number of
phases that grows with its logarithm. The ``size`` is a typical value of
the time (``scale``), or less where less must be told apart, and a level
may take more steps than its number (``Grid``):

- What has happened by an age asked for is made of times that short: the
  ``size`` is no more than the first of the ages.
- A phase is left at one rate, so it spreads a life's failures evenly over
  its first step, where a life with early failures has most of them at its
  start, and one that wears out none. A unit just repaired finds the
  others up, and one put in with the others finds them as new, so how
  early a failure is matters however short the step: the steps are halved
  until the first one's two halves have as many failures as each other, to
  within ``rtol`` of the lives (``_early``). A repair's early ends matter
  no more than its others: what else fails in it goes by how long it is,
  its mean.
- Units whose lives are much alike fail close together, and the phases of
  such a life blur that: they come to be passed at times ever further
  apart. A life takes as many more steps as leave that spread under half
  its own (``_finer``). On coarser ones the levels may agree by accident.

The grid stops where the time has ended but for ``_TAIL`` of its
probability, or, when only the ages up to the ``last`` matter, once the
phases are passed by then with no more probability than that (a time in
the last phase stays in it, ending at its rate). A step in which the time,
on average, ends before the step is half over is no phase of its own but
goes with the one before: no phase is passed much faster than its step.

A life that runs faster or slower while others are down (a diagram's
``dependencies``) passes its phases so many times as fast meanwhile. The
ages it comes to by a time are then so many times as large, or as small:
its grid is that for them (``Grid.speeds``).
"""

import math
from typing import Callable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd._common import _cdf, _constant_rate
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    distribution_name,
    failure_time_scale,
    never_fails,
)
from repyability.rbd._point_availability import _cell_integrals, knots
from repyability.rbd._repair_delay import DelayedRepair

#: The levels a value is worked out at, each finer than the last.
LEVELS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
#: The fewest levels a value that is not exact is extrapolated from, and
#: the least it may then settle at.
FEWEST = 4
LEAST = LEVELS[FEWEST - 1]
#: The probability of a time's tail that the phases leave out, and that of
#: passing the last of them within the ages that matter.
_TAIL = 1e-13
#: The factor within which ages asked for share a grid (see ``Grid``). The
#: last of them take phases enough for the first, so a wide one makes chains
#: too large for ages that a grid of their own would do for.
BAND = 2.0
#: The most phases an Erlang is written out in.
_ERLANG = 64


class Grid(NamedTuple):
    """How finely a time is followed (see the module's notes): in steps of
    a ``level``th; for ages from ``first`` up to ``BAND`` times as long,
    the longest of them ``last``; with a life's early failures told from
    its later ones to within ``rtol`` of the lives; and for a life that runs
    at any speed between the two ``speeds``, by a clock that shows those
    ages."""

    level: int
    first: float = math.inf
    last: float = math.inf
    rtol: float = 1e-3
    speeds: Tuple[float, float] = (1.0, 1.0)


class Phases(NamedTuple):
    """A time's phases: the rate each is left at, and the probability
    that the time ends on leaving it (otherwise the next phase follows; a
    time in the last phase of a run stays until it ends).

    ``fresh`` is the phase a time that starts in the chain's course
    starts in. It is 0 unless the time going on at the chain's start is
    another (a life at an age, a repair going on for a while): that one's
    phases then come first, from phase 0, and end where ``fresh`` starts.
    ``exact`` says whether the phases are the time's own distribution.
    """

    rates: tuple
    ends: tuple
    fresh: int = 0
    exact: bool = True

    def last(self, phase: int) -> bool:
        """Whether ``phase`` is the last of its run."""
        return phase + 1 == self.fresh or phase + 1 == len(self.rates)


def exponential(rate: float) -> Phases:
    """An exponential time's one phase."""
    return Phases((rate,), (1.0,))


def _erlang(model) -> Optional[Phases]:
    """The phases of a gamma time of a whole shape, or None."""
    if distribution_name(model) != "Gamma" or getattr(model, "extras", None):
        return None
    try:
        shape, rate = (float(value) for value in np.ravel(model.params))
    except MODEL_ERRORS:
        return None
    if shape != round(shape) or not 1 <= shape <= _ERLANG or rate <= 0.0:
        return None
    k = int(shape)
    return Phases((rate,) * k, (0.0,) * (k - 1) + (1.0,))


class Aged:
    """A time that has gone on for ``age``: what is left of it."""

    def __init__(self, model, age: float):
        self.model, self.age = model, float(age)
        self._cdf = _cdf(model)
        self.passed = float(self._cdf(np.array([self.age]))[0])

    def ff(self, x):
        x = np.asarray(x, dtype=float)
        left = 1.0 - self.passed
        if left <= 0.0:
            return np.ones(x.shape)
        return (self._cdf(self.age + x) - self.passed) / left


def scale(model) -> float:
    """A typical value of the time, to size its grid by: its mean, or its
    median where it has none."""
    size = failure_time_scale(model)
    if not (math.isfinite(size) and size > 0.0):
        try:
            size = float(np.ravel(model.qf(np.array([0.5])))[0])
        except MODEL_ERRORS:
            size = math.nan
    if not (math.isfinite(size) and size > 0.0):
        raise NotImplementedError(
            "A time with neither a mean nor a median has no scale to "
            "size its phases by: estimate the first failure by simulation "
            "(method='simulate')."
        )
    return size


def exact(model) -> Optional[Phases]:
    """The phases of a time that has them exactly, or None."""
    if isinstance(model, DelayedRepair):
        delay, repair = exact(model.delay), exact(model.repair)
        if delay is None or repair is None:
            return None
        # Out of the delay's last phase, the repair's first follows.
        return Phases(
            delay.rates + repair.rates,
            (0.0,) * len(delay.rates) + repair.ends,
        )
    rate = _constant_rate(model)
    if rate is not None:
        return exponential(rate)
    return _erlang(model)


def _ages(size: float, level: int, count: int) -> np.ndarray:
    """The grid's first ``count`` steps' edges (see the module's notes)."""
    beyond = np.arange(1.0, count - level + 1.0)
    with np.errstate(over="ignore"):
        return size * np.concatenate(
            [np.arange(level + 1.0) / level, (1.0 + 1.0 / level) ** beyond]
        )


def _early(cdf: Callable, size: float, rtol: float) -> float:
    """``size``, halved until the two halves of its first step, at the
    least level a value may settle at, see as many of the time's ends as
    each other, to within ``rtol`` of them all."""
    step = size / LEAST
    while True:
        half, whole = cdf(np.array([0.5, 1.0]) * step)
        if abs(2.0 * half - whole) <= rtol:
            return step * LEAST
        step *= 0.5


def _finer(survival: Callable, size: float, by: float) -> float:
    """How many times as many steps the grid of a life needs (it is of
    ``size`` without them), for its phases' own spread to be no more than
    half of the life's ``by`` an age, at the least level a value may settle
    at. An Erlang of ``k`` phases has a spread of ``1 / sqrt(k)`` of its
    mean."""
    count = 16 * LEAST
    while True:
        # As far as the age by which all but 0.16 of the lives have ended: a
        # life much of which ends at once has a small ``size`` (``_early``).
        ages = _ages(size, LEAST, count)
        left = survival(ages)
        if left[-1] <= 0.16 or not np.isfinite(ages[-1]):
            break
        count *= 2
    early, middle, late = np.interp([-0.84, -0.5, -0.16], -left, ages)
    alike = (2.0 * middle / (late - early)) ** 2
    needed = 2.0 * alike * min(by / middle, 1.0) / LEAST
    return max(math.ceil(4.0 * needed) / 4.0, 1.0)


def _stages(ages: np.ndarray, left: np.ndarray, survival, splits) -> tuple:
    """How long each phase of the grid of ``ages`` lasts on average, and the
    probability that the time ends in it: ``left`` is what is left of the
    time at each age. A step that a time that reaches it does not, on
    average, live half of goes with the one before."""
    steps, lasts = np.diff(ages), _cell_integrals(survival, ages, splits)
    lasts /= left[:-1]
    own = lasts >= 0.5 * steps
    own[0] = True
    at = np.flatnonzero(own)
    begun, over = left[at], np.append(left[at[1:]], left[-1])
    lasts = np.add.reduceat(lasts * left[:-1], at) / begun
    lasts[0] = max(lasts[0], 0.5 * steps[0])
    return lasts, 1.0 - over / begun


def _reached(lasts: np.ndarray, by: float) -> Optional[int]:
    """How many of the phases may be reached ``by`` a time, all but
    ``_TAIL`` of the probability (by Chernoff's bound), each lasting
    ``lasts`` on average; None if it takes more than these."""
    passed = np.zeros(len(lasts))
    for c in 2.0 ** np.arange(13):
        passed = np.minimum(passed, c - np.cumsum(np.log1p(c * lasts / by)))
    beyond = passed <= math.log(_TAIL)
    return int(np.argmax(beyond)) + 1 if beyond.any() else None


def approximate(
    model, grid: Grid, age: float = 0.0, life: bool = False
) -> Phases:
    """The phases of the time's mixture of Erlangs on ``grid`` (see the
    module's notes), of what is left of it at ``age``."""
    time = Aged(model, age) if age > 0.0 else model
    cdf = _cdf(time)
    never = never_fails(model)
    if age > 0.0:
        never = min(never / max(1.0 - time.passed, _TAIL), 1.0)

    def survival(x: np.ndarray) -> np.ndarray:
        return 1.0 - np.clip(cdf(x), 0.0, 1.0)

    slowest, fastest = grid.speeds
    size, level = min(scale(model), slowest * grid.first), grid.level
    if life and never < 1.0:
        size = _early(cdf, size, grid.rtol)
        level = int(
            level
            * _finer(
                lambda x: (survival(x) - never) / (1.0 - never),
                size,
                BAND * fastest * grid.first,
            )
        )
    splits = np.asarray(knots(model)) - age
    count = 4 * level
    while True:
        ages = _ages(size, level, count)
        left = np.minimum.accumulate(survival(ages))
        left[0] = 1.0
        # Up to the first age by which the time is over.
        ended = left[1:] <= never + _TAIL
        steps = int(np.argmax(ended)) + 1 if ended.any() else count
        lasts, ends = _stages(
            ages[: steps + 1], left[: steps + 1], survival, splits
        )
        reached = (
            len(lasts) if ended.any() else _reached(lasts, fastest * grid.last)
        )
        if ended.any() and never > 0.0:
            # The rest never end: a phase of their own.
            lasts, ends = np.append(lasts, lasts[-1]), np.append(ends, 0.0)
            reached = len(lasts)
        if reached is not None:
            return Phases(
                tuple(1.0 / lasts[:reached]),
                tuple(ends[:reached]),
                exact=False,
            )
        count *= 2


def _started(time, grid: Grid, age: float, life: bool) -> Phases:
    own = exact(time)
    if own is not None and (age <= 0.0 or len(own.rates) == 1):
        return own
    return approximate(time, grid, age, life)


def phases(model, grid: Grid, age: float = 0.0, life: bool = False) -> Phases:
    """The time's phases: its own where it has them, its mixture of
    Erlangs on ``grid`` otherwise (``life``: whether it is a life). At an
    ``age``, what is left of it comes first and a fresh time's phases after
    (``Phases.fresh``); an exponential time is the same at any age."""
    after = _started(model, grid, 0.0, life)
    if age <= 0.0 or (after.exact and len(after.rates) == 1):
        return after
    first = _started(model, grid, age, life)
    return Phases(
        first.rates + after.rates,
        first.ends + after.ends,
        fresh=len(first.rates),
        exact=False,
    )


class Unaffordable(Exception):
    """A level of phases whose chain is too large to work out."""


class NotSettled(NotImplementedError):
    """The levels of phases that could be worked out do not agree to the
    accuracy asked for."""


def converged(
    value: Callable[[int, np.ndarray], np.ndarray],
    rtol: float,
    size: Callable[[np.ndarray], np.ndarray],
    exact: bool,
    instead: str,
    count: int = 1,
) -> np.ndarray:
    """``count`` values as the levels grow, extrapolated, each taken
    finer only until it has settled.

    ``value(level, which)`` gives the values ``which`` (indices) at a
    level. A value's error at a level is a series in the step's size, so
    the levels' values are extrapolated to a step of none (by Neville's
    scheme: each column takes out a power of the step). The levels are
    taken until three successive extrapolations of a value agree, each to
    within ``rtol * size(values)`` of the next (two may by accident; it is
    element by element, and ``size`` is positive), from at least ``FEWEST``
    levels; a value that has settled is not worked out again. ``value``
    raises ``Unaffordable`` at a level that is too large; ``NotSettled``
    is then raised, saying how far the values agreed and what to do
    ``instead``. An ``exact`` value is its first level's.
    """
    every = np.arange(count)
    if exact:
        try:
            return np.asarray(value(LEVELS[0], every), dtype=float)
        except Unaffordable as error:
            raise NotImplementedError(f"{error}.{instead}") from None
    best, apart = np.full(count, np.nan), np.full(count, math.inf)
    which = every
    table: List[List[np.ndarray]] = []
    agreed = math.inf
    short: Exception = Unaffordable(
        "Its values have not settled at the finest phases taken"
    )
    for j, level in enumerate(LEVELS):
        try:
            got = np.asarray(value(level, which), dtype=float)
        except Unaffordable as error:
            short = error
            break
        if not np.all(np.isfinite(got)):
            best[which] = got
            return best
        row = [np.full(count, np.nan)]
        row[0][which] = got
        for m in range(1, j + 1):
            finer = level / LEVELS[j - m] - 1.0
            row.append(row[m - 1] + (row[m - 1] - table[j - 1][m - 1]) / finer)
        table.append(row)
        best[which] = row[-1][which]
        if j:
            before, apart = apart, np.abs(row[-1] - table[j - 1][-1])
            gaps = np.maximum(apart, before)[which] / size(best)[which]
            agreed = float(np.max(gaps))
            if j + 1 >= FEWEST:
                which = which[gaps > rtol]
                if not which.size:
                    return best
    reached = (
        f"it takes {FEWEST} levels of them, more than it could"
        if len(table) < FEWEST
        else f"the last levels it could take agree to {agreed:.1e} of "
        f"their size, short of rtol={rtol:g} (a looser rtol takes them)"
    )
    raise NotSettled(
        f"{short}: the lives and repairs that are not exponential are "
        "followed as phases, on finer and finer grids of ages, and "
        f"{reached}.{instead}"
    )
