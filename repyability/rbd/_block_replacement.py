"""Exact long-run values of a component under block replacement.

Under block replacement every ``T``, a unit is replaced, as new, at each
multiple of ``T`` at which it is up. Between those times it fails and is
repaired as usual, and a replacement that falls while it is down (being
repaired, or still being replaced) is skipped. The block times at which the
unit is up are regeneration points, so by the renewal-reward theorem its
long-run availability and failure frequency are its mean up time and mean
number of failures per cycle, from one such replacement to the next, over
the cycle's mean length.

The repairs of a cycle and its one replacement are over by its end, so its
mean down time is its mean number of failures of a mean repair each, and a
mean replacement.

Put into service as new within a block interval, a unit is an alternating
renewal process of lives and repairs up to the next block time. Its
expected number of failures ``N(x)`` and probability of being up ``A(x)``,
a time ``x`` after it was put into service, solve renewal equations whose
renewal distribution ``H`` is that of a life plus a repair. A repair still
going on at a block time carries the unit into the next interval, where it
starts as new once the repair is done. The cycle ends at the first block
time at which the unit is up.

Over time and through a cycle the unit is followed by the same steps, from
one block time to the next (``_followed``): over time a block time at which
it is up starts its replacement; through a cycle it ends the cycle, and what
follows is given that the cycle goes on. Each of its long-run values over an
interval is the sum of the cycle's intervals' over their mean number, which
gives the interval that repeats in the long run too (``BlockCycle.settled``).

A small probability of being down keeps its digits: it is worked out as
itself, never as one less the probability of being up. A unit is down if it
is still to be put into service, or has failed since and is in a repair, and
each part is a sum of positive terms.

Everything is computed on a grid of step ``h``. An integral against a
distribution uses the distribution's exact increments over each grid cell
(from its CDF, or from the integral of its survival function), so atoms
(instant or fixed-length repairs and replacements) and densities that are
infinite at 0 are handled. The renewal equations are solved by the midpoint
rule, and where the unit is put into service within an interval is kept as
masses on the grid points, each spread over the two nearest so that its
mean is kept. The error falls as ``h ** 2``.
"""

import math
from itertools import repeat
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import numpy as np

from ._model_utils import (
    MODEL_ERRORS,
    distribution_name,
    model_mean,
    never_fails,
)
from ._point_availability import _cell_integrals, knots, on_grid

_GAUSS = np.polynomial.legendre.leggauss(8)

#: A cycle is followed, one block interval after another, until one adds no
#: more than this share of each of its values (see ``_over_a_cycle``).
_TAIL = 1e-14
#: The most block intervals followed in one cycle.
_MAX_INTERVALS = 100_000
#: Grid steps per block interval: at least, at most, and per interquartile
#: range of the lives.
_MIN_STEPS, _MAX_STEPS, _STEPS_PER_SPREAD = 2_000, 20_000, 40
#: The most grid steps of a plan's last stretch, after its last time (see
#: ``plan_availability``).
_MAX_LAST_STEPS = 80_000
#: The longest grid, in steps, for the repairs and replacements that carry a
#: unit from one block interval into the next.
_MAX_GRID = 4_000_000
#: The most values kept over time (intervals times grid points, see
#: ``_over_time``), and the change from one interval to the next, relative to
#: the values, below which they have settled into repeating (``_unchanged``).
_MAX_VALUES = 2**22
_SETTLED = 1e-12
_UNSUPPORTED = "Estimate them by simulation, with availability() or cost()."


def _values(function, x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):  # e.g. log(0)
        values = function(x.ravel())
    return np.asarray(values, dtype=float).reshape(x.shape)


def _running(values: np.ndarray, h: float) -> np.ndarray:
    """The integral of ``values``, linear between points ``h`` apart, from
    the first to each."""
    cells = 0.5 * h * (values[1:] + values[:-1])
    return np.concatenate([[0.0], np.cumsum(cells)])


def _cumulative(function, edges: np.ndarray) -> np.ndarray:
    """``integral_0^e function`` at each of ``edges`` (increasing, from 0),
    by 8-point Gauss-Legendre quadrature on each cell."""
    points, weights = _GAUSS
    a, b = edges[:-1], edges[1:]
    half = 0.5 * (b - a)
    nodes = (a + half)[:, None] + half[:, None] * points[None, :]
    cells = half * (_values(function, nodes) @ weights)
    return np.concatenate([[0.0], np.cumsum(cells)])


class _Duration:
    """A repair or replacement time: ``None`` (instant), a fixed time, or a
    surpyval model."""

    def __init__(self, model, what: str, node):
        self.model = model
        self.fixed = None
        if model is None:
            self.fixed = 0.0
        elif distribution_name(model) == "ExactEventTime":
            self.fixed = float(np.ravel(model.params)[0])
        elif distribution_name(model) is None:
            raise NotImplementedError(
                f"Component {node!r}: its {what} model is not a surpyval "
                "parametric model, which the exact block-replacement values "
                f"need. {_UNSUPPORTED}"
            )
        elif never_fails(model) > 0.0:
            raise NotImplementedError(
                f"Component {node!r}: some of its {what}s never end (p < 1), "
                "so it would end up down for good under block replacement. "
                f"{_UNSUPPORTED}"
            )

    def mean(self) -> float:
        return self.fixed if self.fixed is not None else model_mean(self.model)

    def tail(self) -> float:
        """A time by which the duration is all but surely over."""
        if self.fixed is not None:
            return self.fixed
        try:
            return float(np.ravel(self.model.qf(np.array([1 - 1e-12])))[0])
        except MODEL_ERRORS:  # pragma: no cover - surpyval models have qf
            return 50.0 * self.mean()

    def past(self, interval: float) -> int:
        """How many block times after the one it starts at it may last
        past."""
        return max(0, math.ceil(self.tail() / interval) - 1)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        """``P(duration <= x)`` for ``x >= 0``."""
        if self.fixed is not None:
            return (x >= self.fixed).astype(float)
        return np.clip(_values(self.model.ff, x), 0.0, 1.0)

    def sf(self, x: np.ndarray) -> np.ndarray:
        """``P(duration > x)`` for ``x >= 0``."""
        if self.fixed is not None:
            return (x < self.fixed).astype(float)
        return np.clip(_values(self.model.sf, x), 0.0, 1.0)

    def lasts(self, x: np.ndarray) -> np.ndarray:
        """``P(duration >= x)`` for ``x >= 0``: that it is still going on as
        what falls due at ``x`` is taken, before anything that ends then (the
        order of events at one instant, see ``_events._EventQueue``). A unit
        back as its next replacement or inspection falls due misses it."""
        if self.fixed is not None:
            return (x <= self.fixed).astype(float)
        return self.sf(x)

    def in_progress(self, edges: np.ndarray) -> np.ndarray:
        """The integral of ``P(duration > v)`` from the first of the grid
        ``edges`` to each (from 0, the expected time it has run, of the
        first ``x``; up to a constant, for one of a fixed length): each
        cell split at the duration's quantiles, as it may be far shorter
        than a cell."""
        if self.fixed is not None:
            return np.minimum(edges, self.fixed)
        cells = _cell_integrals(self.sf, edges, knots(self.model))
        return np.concatenate([[0.0], np.cumsum(cells)])


def _check_life(life, node) -> None:
    name = distribution_name(life)
    if name is None or name in (
        "ExactEventTime",
        "FixedEventProbability",
        "Bernoulli",
    ):
        raise NotImplementedError(
            f"Component {node!r}: the exact block-replacement values need a "
            "surpyval parametric lifetime with a density; its reliability "
            f"model is not one. {_UNSUPPORTED}"
        )
    if float(getattr(life, "f0", 0.0) or 0.0) > 0.0:
        raise NotImplementedError(
            f"Component {node!r}: some of its units are dead on arrival "
            "(f0 > 0), which the exact block-replacement values do not "
            f"cover. {_UNSUPPORTED}"
        )


def _steps(life, interval: float, replace: Optional[_Duration] = None) -> int:
    """Grid steps per block interval: enough to resolve the lives, and so
    that a replacement of a fixed length (``replace``) ends at one of the
    grid's points, where the units put into service then start, if it and
    the interval are whole multiples of a time that long (``on_grid``)."""
    p = 1.0 - never_fails(life)
    quartiles = np.ravel(life.qf(np.array([0.25 * p, 0.75 * p])))
    spread = float(quartiles[1] - quartiles[0])
    if not np.isfinite(spread) or spread <= 0.0:
        steps = _MAX_STEPS
    else:
        wanted = int(np.ceil(_STEPS_PER_SPREAD * interval / spread))
        steps = int(np.clip(wanted, _MIN_STEPS, _MAX_STEPS))
    end = math.fmod(replace.fixed or 0.0, interval) if replace else 0.0
    aligned = interval / on_grid(interval / steps, end, interval)
    whole = round(aligned)
    return whole if abs(aligned - whole) <= 1e-9 * whole else steps


def _renewal(H: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``X(x) = b(x) + integral_0^x X(x - s) dH(s)`` on the grid for
    each row ``b`` of ``rhs``, by the midpoint rule: ``X`` at the middle of
    each cell of ``s`` is the mean of its values at the cell's ends."""
    steps = len(H) - 1
    # c[j] = dH_j / 2 for the j-th cell (c[0] and c[steps + 1] are 0);
    # X[i - k] weighs e[k - 1] = c[k] + c[k + 1], and X[0] weighs c[i].
    c = np.concatenate([[0.0], 0.5 * np.diff(H), [0.0]])
    e = c[1:-1] + c[2:]
    X = np.empty_like(rhs)
    X[:, 0] = rhs[:, 0]
    denominator = 1.0 - c[1]
    # The rows of X in reverse order, so that X[i - 1], ..., X[1] is a
    # contiguous slice.
    backwards = np.zeros_like(rhs)
    last = steps  # backwards[:, last] is X[:, 0]
    backwards[:, last] = X[:, 0]
    for i in range(1, steps + 1):
        total = rhs[:, i] + c[i] * X[:, 0]
        if i > 1:
            start = last - i + 1  # X[i - 1] ... X[1]
            total = total + backwards[:, start:last] @ e[: i - 1]
        X[:, i] = total / denominator
        backwards[:, last - i] = X[:, i]
    return X


def _masses(
    total: float, wait: np.ndarray, held: np.ndarray, steps: int, h: float
):
    """Where a unit is put into service in a block interval, as masses on
    the interval's grid points: ``total``, the probability that it is, from
    the interval's start on; ``wait``, the probability on the grid that it
    is still to be; and ``held``, the integral of ``wait``. Each part of the
    distribution goes to the two nearest grid points, so its mean is kept;
    at the interval's end only the part before it counts (the rest belongs
    to the next interval)."""
    w = np.empty(steps + 1)
    w[0] = total - held[1] / h
    w[1:steps] = -np.diff(held[: steps + 1], 2) / h
    w[steps] = (held[steps] - held[steps - 1]) / h - wait[steps]
    return w


def _failing(w: np.ndarray, N: np.ndarray, h: float) -> np.ndarray:
    """The failures in each cell of an interval, per unit time, of the units
    put into service in it (``w``, masses on its points), each with ``N``
    expected failures by each time after: from ``N``'s own increments, so
    that a cell with few keeps its digits."""
    from scipy.signal import fftconvolve

    return fftconvolve(w[:-1], np.diff(N))[: len(N) - 1] / h


class _Grid(NamedTuple):
    """What a unit under block replacement is followed on: the grid over a
    block interval (step ``h``) and the ``length + 1`` points ``rho`` after
    its start that a repair or replacement can reach; for a unit put into
    service as new at the interval's start, over the interval, its expected
    failures ``N``, and its probability of being down ``D`` (in a repair)
    and of being up ``A``, one less it; ``in_repair``, the integral of the
    repair's survival function over each cell; and the repair and the
    replacement."""

    interval: float
    steps: int
    h: float
    grid: np.ndarray
    length: int
    rho: np.ndarray
    N: np.ndarray
    D: np.ndarray
    A: np.ndarray
    in_repair: np.ndarray
    fix: _Duration
    replace: _Duration
    #: With ``starts``: the expected number of units put into service after
    #: a repair by each grid time, ``M`` (the renewal function of a life
    #: and a repair); and ``integral_0^x G``, ``G`` the repair's CDF, on the
    #: long grid.
    renewals: Optional[np.ndarray] = None
    done: Optional[np.ndarray] = None
    #: With ``starts``: ``H``, the CDF of a life plus a repair, on the
    #: grid (from one unit put into service to the next, after a repair).
    H: Optional[np.ndarray] = None


def _grid(
    life,
    repair,
    duration,
    interval: float,
    node,
    starts: bool = False,
    life_checked: bool = True,
    steps: Optional[int] = None,
) -> _Grid:
    """The grid and renewal functions of a unit under block replacement
    (see ``block_cycle`` for the arguments; ``starts``: with the renewal
    function of the units put into service, for replacement on
    condition; ``life_checked=False``: the life is a degradation
    process, which ``_level_replacement`` checks itself; ``steps``: the
    grid's steps over the interval, by default ``_steps``)."""
    from scipy.signal import fftconvolve

    if life_checked:
        _check_life(life, node)
    fix = _Duration(repair, "repair", node)
    replace = _Duration(duration, "replacement", node)
    T = float(interval)
    if steps is None:
        steps = _steps(life, T, replace)
    h = T / steps
    grid = h * np.arange(steps + 1)

    F = np.clip(_values(life.ff, grid), 0.0, 1.0)  # a life's CDF
    F[0] = 0.0

    # How far the repairs and replacements that carry a unit from one
    # interval into the next can reach.
    reach = max(fix.tail(), replace.tail())
    length = int(np.ceil(reach / h)) + steps + 2
    if length + steps > _MAX_GRID or not np.isfinite(reach):
        raise NotImplementedError(
            f"Component {node!r}: its repairs or replacements can take far "
            "longer than its block interval, too long to follow on the grid "
            f"of the exact block-replacement values. {_UNSUPPORTED}"
        )
    long_grid = h * np.arange(length + steps + 1)
    # The block times on it to the last bit, so that a time that ends at one
    # does (see ``_Duration.lasts``).
    long_grid[::steps] = T * np.arange(len(long_grid[::steps]))

    # A life plus a repair, H = F * G, with each cell's life taken at a
    # constant density and the repair integrated exactly over it.
    repaired = fix.in_progress(long_grid)
    done = long_grid - repaired  # integral_0^x G, G the repair CDF
    ended = np.diff(F) / h
    H = np.zeros(steps + 1)
    H[1:] = fftconvolve(ended, np.diff(done[: steps + 1]))[:steps]
    H = np.clip(H, 0.0, 1.0)
    # The repair still going on at a block time, for a failure in each cell
    # before it: its integral over the cell, from the end of the interval.
    in_repair = np.diff(repaired)
    # In the repair after its first failure: F - H, as itself.
    first = np.zeros(steps + 1)
    first[1:] = fftconvolve(ended, in_repair[:steps])[:steps]

    rows = [F, np.maximum(first, 0.0)] + ([H] if starts else [])
    solved = _renewal(H, np.vstack(rows))
    N, D = solved[0], solved[1]
    return _Grid(
        T,
        steps,
        h,
        grid,
        length,
        long_grid[: length + 1],
        N,
        D,
        1.0 - D,
        in_repair,
        fix,
        replace,
        solved[2] if starts else None,
        done if starts else None,
        H if starts else None,
    )


def _later(values: np.ndarray, g: _Grid) -> np.ndarray:
    """``values`` on ``g.rho`` from an interval's start, on ``g.rho`` from
    its end (none past the last of them)."""
    steps = g.steps
    return np.concatenate([values[steps:], np.zeros(steps)])


def _carry(wait: np.ndarray, held: np.ndarray, density: np.ndarray, g: _Grid):
    """Into the next interval: the probability that the unit is still to be
    put into service a time after this interval's end, on ``g.rho`` from
    that end, and its integral. That is what was still to be by then (from
    ``wait``, that probability from this interval's start, and ``held``,
    its integral; whatever is left at the end of ``g.rho`` is put into
    service there), and the repairs still going on, of the failures in each
    of this interval's cells (``density``, per unit time)."""
    from scipy.signal import fftconvolve

    steps, h, length = g.steps, g.h, g.length
    rest = held[steps:] - held[steps]
    wait = _later(wait, g)
    held = np.concatenate([rest, np.full(steps, rest[-1])])
    if g.fix.fixed != 0.0:
        ongoing = fftconvolve(
            g.in_repair[: steps + length], density, mode="valid"
        )[: length + 1]
        ongoing = np.maximum(ongoing, 0.0)
        wait = wait + ongoing
        held = held + _running(ongoing, h)
    return wait, held


class Begun(NamedTuple):
    """A repair or a replacement begun at an exact time that may still be
    going on: the ``chance`` that it was begun (over the chance that it lasts
    as long as it has, for one known to be going on), how long before the
    start it began (``since``), the ``time`` it takes, and whether it is
    ``planned`` (a replacement)."""

    chance: float
    since: float
    time: _Duration
    planned: bool

    def later(self, by: float) -> "Begun":
        """The same, from a start ``by`` later."""
        return self._replace(since=self.since + by)

    def lasts(self, s: np.ndarray) -> np.ndarray:
        """The probability that it is still going on at each time ``s``
        after the start, as what is due then finds it."""
        return self.chance * self.time.lasts(self.since + s)

    def over(self) -> bool:
        """Whether it is all but surely over at the start: still going on
        with no more than 1e-12 of the chance that it was begun (for one
        known to be going on then, that it is)."""
        left = float(self.lasts(np.zeros(1))[0])
        return left <= 1e-12 * min(self.chance, 1.0)

    def in_progress(self, s: np.ndarray) -> np.ndarray:
        """How long it is expected to go on by each time of ``s``, a grid
        from the start."""
        gone = self.time.in_progress(self.since + s)
        return self.chance * (gone - gone[0])


class BlockAvailability(NamedTuple):
    """The point availability of a unit new at 0 under block replacement,
    interval by interval (see ``block_availability``).

    At the start of the ``k``-th interval the unit is replaced with
    probability ``replaced[k]``, that it is up just before it (none at 0,
    where it starts new); each replacement is still going on a time ``u``
    after it began with probability ``replace.sf(u)``. A time ``s`` after the
    interval's start, the unit is in a repair after a failure with
    probability ``failed[k]`` (on ``grid``, linear between its points).
    ``failures[k]`` is its expected number of failures in the interval by
    each point of ``grid``. If ``settled``, every later interval repeats the
    last one."""

    interval: float
    grid: np.ndarray
    failed: np.ndarray
    replaced: np.ndarray
    replace: _Duration
    settled: bool
    failures: np.ndarray
    #: What was begun before the start of the first interval and may still be
    #: going on: the repair or replacement the unit started in (see
    #: ``BlockHead``), and, for a stretch of a plan, the replacements before
    #: it.
    begun: Tuple[Begun, ...] = ()
    #: Replaced on condition (see ``_condition_replacement``): the
    #: probability that the unit is up at the inspection that starts each
    #: interval (an inspection, charged, whether it replaces the unit or
    #: not); None under block replacement, which has no inspections.
    inspected: Optional[np.ndarray] = None


class _Interval(NamedTuple):
    """One interval of a unit followed from one block time to the next, on
    the grid ``g``: its row of a ``BlockAvailability``. Through a cycle, its
    values are given that the cycle goes on (``replaced``, the probability
    that the block time at its start ends it, that it goes on to there), as
    it does past its start with probability ``going``."""

    g: _Grid
    failed: np.ndarray
    replaced: float
    failures: np.ndarray
    inspected: Optional[float] = None
    going: float = 1.0


def _availability(
    intervals: List[_Interval], settled: bool, begun: Tuple[Begun, ...]
) -> BlockAvailability:
    """``intervals``, on one grid, as a ``BlockAvailability``."""
    g = intervals[0].g
    inspected = None
    if intervals[0].inspected is not None:
        inspected = np.array([each.inspected for each in intervals])
    return BlockAvailability(
        g.interval,
        g.grid,
        np.array([each.failed for each in intervals]),
        np.array([each.replaced for each in intervals]),
        g.replace,
        settled,
        np.array([each.failures for each in intervals]),
        begun,
        inspected,
    )


class BlockCycle(NamedTuple):
    """A unit's long run under block replacement: its regeneration cycle,
    from one replacement to the next, by its mean up time, ``length``, and
    number of ``failures`` and of replacements (``replaced``: 1, or 0 for a
    unit never replaced, whose cycle is a life and a repair); ``settled``,
    the interval that repeats, which is what components replaced at the same
    block times share; and ``down_before``, the probability that the unit is
    down as a block time is taken.

    ``phase`` is the grid over that interval, ``[0, T]``, and
    ``availability`` and ``failure_rate`` the means over each cell between
    its points of the probability that the unit is up, and of its failures
    per unit time. ``before`` and ``after`` are the probabilities that it is
    up just before and just after a block time."""

    up: float
    length: float
    failures: float
    replaced: float
    settled: BlockAvailability
    down_before: float

    @property
    def phase(self) -> np.ndarray:
        return self.settled.grid

    @property
    def availability(self) -> np.ndarray:
        replace, T = self.settled.replace, self.settled.interval
        replacing = sum(
            np.diff(replace.in_progress(self.phase + back * T))
            for back in range(replace.past(T) + 1)
        ) / np.diff(self.phase)
        (failed,), (replaced,) = self.settled.failed, self.settled.replaced
        down = 0.5 * (failed[1:] + failed[:-1]) + replaced * replacing
        return np.clip(1.0 - down, 0.0, 1.0)

    @property
    def failure_rate(self) -> np.ndarray:
        (failures,) = self.settled.failures
        return np.maximum(np.diff(failures) / np.diff(self.phase), 0.0)

    @property
    def before(self) -> float:
        return 1.0 - self.down_before

    @property
    def down_after(self) -> float:
        """The probability that it is down just after a block time: as it
        was, or in its replacement, if that takes time."""
        takes_time = float(self.settled.replace.sf(np.zeros(1))[0])
        down = self.down_before + self.settled.replaced[0] * takes_time
        return min(1.0, float(down))

    @property
    def after(self) -> float:
        return 1.0 - self.down_after


def _long_run(
    row: _Interval, length: float, replaced: float = 1.0
) -> BlockCycle:
    """A unit's ``BlockCycle``, from ``row``, the interval that repeats in
    the long run, and its cycle's mean ``length`` and number of
    replacements."""
    g, T = row.g, row.g.interval
    past = g.replace.past(T)
    # Down as a block time is taken: in a repair, or in a replacement begun
    # at an earlier one.
    going_on = g.replace.lasts(T * np.arange(1.0, past + 2.0)).sum()
    down = min(1.0, float(row.failed[-1] + row.replaced * going_on))
    if row.inspected is not None:
        row = row._replace(inspected=1.0 - down)
    begun = tuple(
        Begun(row.replaced, back * T, g.replace, True)
        for back in range(1, past + 1)
    )
    failures = float(row.failures[-1]) * length / T
    return BlockCycle(
        length - failures * g.fix.mean() - replaced * g.replace.mean(),
        length,
        failures,
        replaced,
        _availability([row], True, begun),
        down,
    )


def _over_a_cycle(following, repeats: Callable, why: str) -> BlockCycle:
    """A unit's long run, from the intervals of one cycle, which
    ``following`` yields with what was carried into each (see
    ``_followed``): each of its values over an interval is the sum of the
    cycle's intervals' over their mean number.

    The sums end once an interval adds next to nothing to any of them, small
    ones included; or once one starts as the last did (``repeats``, of what
    is carried into each): so do all after it, each as likely to be followed
    by another, and the rest is a geometric series."""
    total: Any = 0.0
    last = None
    for count, (each, carried) in enumerate(following):
        adds = each.going * np.concatenate([[1.0], each.failed, each.failures])
        rest = last is not None and repeats(carried, last)
        if count == _MAX_INTERVALS or (rest and each.replaced <= 0.0):
            raise NotImplementedError(
                f"{why} that a cycle could not be followed to its end. "
                f"{_UNSUPPORTED}"
            )
        if rest:
            adds /= each.replaced
        total = total + adds
        if rest or np.all(adds <= _TAIL * total):
            break
        last = carried
    intervals = float(total[0])
    failed, failures = np.split(total[1:] / intervals, 2)
    row = each._replace(
        failed=failed, failures=failures, replaced=1.0 / intervals
    )
    return _long_run(row, intervals * each.g.interval)


def _over_time(
    following, repeats: Callable, horizon: float, g: _Grid, head, why: str
) -> BlockAvailability:
    """A unit's values over ``[0, horizon]`` (from the end of its ``head``,
    if it has one), from its intervals on the grid ``g``, which
    ``following`` yields with what was carried into each (see
    ``_followed``); or until they repeat: once one starts as the last did
    (``repeats``, of what is carried into each), which is all that the rest
    depends on (``horizon`` ``inf``: until they do)."""
    most = max(3, _MAX_VALUES // (g.steps + 1))
    ends = horizon / g.interval
    intervals: List[_Interval] = []
    settled = False
    last = None
    for each, carried in following:
        if len(intervals) >= 2 and repeats(carried, last):
            settled = True
            break
        if len(intervals) == most:
            raise NotImplementedError(
                f"{why} has not settled after {most} intervals, as far as "
                f"the grid can follow it. {_UNSUPPORTED}"
            )
        intervals.append(each)
        last = carried
        if len(intervals) > ends:
            break
    return _availability(intervals, settled, _begun_before(head))


def _stretches(following, head) -> List[BlockAvailability]:
    """The intervals ``following`` yields (as ``_followed`` does), the
    stretches of a plan one after another, each as a ``BlockAvailability``
    of its own, with the replacements of those before it that may still be
    going on."""
    out = []
    begun = _begun_before(head)
    for each, _ in following:
        out.append(_availability([each], False, begun))
        length, replace = each.g.interval, each.g.replace
        begun += (Begun(each.replaced, 0.0, replace, True),)
        begun = tuple(one.later(length) for one in begun)
        begun = tuple(one for one in begun if not one.over())
    return out


class BlockHead(NamedTuple):
    """How a unit started from a state reaches its first block time,
    ``length`` after the start (see ``block_availability``):
    ``failures(u)``, its expected failures before each ``u`` up to it; and
    ``under_way``, the repair or replacement it was in at the start (None if
    it was up), which may carry on past the block time."""

    length: float
    failures: Callable[[np.ndarray], np.ndarray]
    under_way: Optional[Begun] = None


def _begun_before(head) -> Tuple[Begun, ...]:
    """What a unit was in at its start, from the end of its ``head``."""
    if head is None or head.under_way is None:
        return ()
    return (head.under_way.later(head.length),)


def _late(head, h: float, most: int) -> Tuple[np.ndarray, np.ndarray]:
    """The points a step ``h`` apart back from the end of ``head`` to its
    start (``most`` steps, at most), and the failures in each cell between
    them, per unit time."""
    cells = min(max(1, int(np.ceil(head.length / h - 1e-9))), most)
    back = np.maximum(head.length - h * np.arange(cells + 1), 0.0)
    counts = np.asarray(head.failures(back), dtype=float)
    return back, np.maximum(counts[:-1] - counts[1:], 0.0) / h


def _head_start(head, g: _Grid):
    """What is carried into the first interval after ``head`` (see
    ``block_availability``), as from one to the next (see ``_followed``):
    the repairs going on at the block time, of the failures before it, in
    cells of the grid's step back from it (each taken at a constant density,
    the repair integrated exactly over the cell, as ``_carry`` takes them);
    what the unit was in at the start; and the integral of the two."""
    from scipy.signal import fftconvolve

    h, length, rho = g.h, g.length, g.rho
    wait = np.zeros(length + 1)
    if g.fix.fixed != 0.0:
        # As far back as a repair can still be going on.
        _, late = _late(head, h, len(g.in_repair))
        cells = len(late)
        wait = fftconvolve(g.in_repair, late[::-1])
        wait = np.clip(wait[cells - 1 : cells + length], 0.0, 1.0)  # noqa
    begun, held = np.zeros(length + 1), _running(wait, h)
    for one in _begun_before(head):
        begun = begun + one.lasts(rho)
        held = held + one.in_progress(rho)
    return wait, begun, held


def _put_in_since(head, g: _Grid, node) -> np.ndarray:
    """The units put into service from the start of ``head`` to its end, by
    how long before the end, on the grid (``0, h, 2h, ...``): one after each
    repair of the failures before it (in cells of the grid's step back from
    it, each repair integrated exactly over its cell), and after what was
    going on at the start, if that takes a varying time (over at a time
    known, its unit is ``head.first``). Half of each cell's go to each of
    its ends."""
    from scipy.signal import fftconvolve

    assert g.done is not None  # starts=True
    if head.length > g.h * _MAX_GRID:
        raise NotImplementedError(
            f"Component {node!r}: it is inspected so soon after its first "
            "inspection, against the time to the first, that the ages of its "
            f"units there are too many to follow. {_UNSUPPORTED}"
        )
    back, late = _late(head, g.h, _MAX_GRID)
    cells = len(late)
    # The repair's CDF, integrated over each cell of the time since a
    # failure: over, past the grid.
    over = np.full(cells, g.h)
    known = np.diff(g.done)[:cells]
    over[: len(known)] = known
    # The units put in by each point back from the end.
    put_in = np.zeros(cells + 1)
    put_in[:cells] = fftconvolve(late, over[::-1])[
        cells - 1 : 2 * cells - 1  # noqa: E203
    ]
    one = head.under_way
    if one is not None and one.time.fixed is None:
        put_in += 1.0 - one.lasts(back)
    within = np.maximum(put_in[:-1] - put_in[1:], 0.0)
    masses = np.zeros(cells + 1)
    masses[:-1] += 0.5 * within
    masses[1:] += 0.5 * within
    return masses


def _unchanged(new: np.ndarray, old: np.ndarray) -> bool:
    """Whether what is carried into an interval is what was carried into the
    last: no value differs by more than ``_SETTLED`` of the largest."""
    return bool(np.max(np.abs(new - old)) <= _SETTLED * np.max(new))


def _onto(wait, begun, held, g: _Grid, onto: _Grid):
    """What is carried into an interval (see ``_followed``), on ``g.rho``,
    put onto the points ``onto.rho`` of its grid, where its step differs:
    linear between ``g``'s points (for ``held``, that is the masses put into
    service at those points, each then spread over the two nearest points of
    the new grid, so that its mean is kept), and past them as ``_carry``
    extends them, none left."""
    if onto is g:
        return wait, begun, held
    x = onto.rho
    return (
        np.interp(x, g.rho, wait, right=0.0),
        np.interp(x, g.rho, begun, right=0.0),
        np.interp(x, g.rho, held),
    )


def _hat_after(x: np.ndarray, at: float, h: float) -> np.ndarray:
    """The share of each grid point's hat (the triangle of width ``2 h``
    over it, which a mass put on the point stands for) at or after
    ``at``."""
    u = (at - np.asarray(x, dtype=float)) / h
    return np.where(
        u <= -1.0,
        1.0,
        np.where(
            u <= 0.0,
            1.0 - 0.5 * (1.0 + u) ** 2,
            np.where(u < 1.0, 0.5 * (1.0 - u) ** 2, 0.0),
        ),
    )


def _switched_starts(w: np.ndarray, g: _Grid, at: float) -> np.ndarray:
    """The units put into service from ``at`` on, in an interval whose
    units have another life from ``at`` (a unit kept in service at an
    upgrade, see ``plan_availability``'s ``switch``), that are not the
    renewals of a unit put in from ``at``: as masses on ``g``'s points.

    The units put into service are those of ``w`` (the interval's own
    starts, masses on its points) and their renewals after a repair, by
    the old life (``g.renewals``; each cell's half to each of its ends).
    Of each point's mass, the share of its hat before ``at`` is the old
    life's; the next put-in of each of those, by ``u`` after ``at``, is
    ``sum_i old_i (H(u - x_i) - H(at - x_i))``. These and the share of
    ``w`` from ``at`` start the units of the new life, whose own renewals
    follow from them."""
    from scipy.signal import fftconvolve

    steps, x = g.steps, g.grid
    assert g.renewals is not None and g.H is not None
    after = _hat_after(x, at, g.h)
    renewed = np.diff(fftconvolve(w, g.renewals)[: steps + 1])
    starts = w.copy()
    starts[:-1] += 0.5 * renewed
    starts[1:] += 0.5 * renewed
    old = starts * (1.0 - after)
    reached = fftconvolve(old, g.H)[: steps + 1]
    by_then = float(old @ np.interp(at - x, x, g.H, left=0.0))
    carried = np.where(x >= at, np.maximum(reached - by_then, 0.0), 0.0)
    cells = np.diff(carried)
    out = w * after
    out[:-1] += 0.5 * cells
    out[1:] += 0.5 * cells
    return out


def _followed(
    grids, head: Optional[BlockHead] = None, switch=None, cycle: bool = False
):
    """A unit followed from one block time to the next (see
    ``block_availability``), each interval on its own grid of ``grids``
    (one grid again and again, on a period; one for each stretch between
    the times of a plan, ``plan_availability``): each as an ``_Interval``,
    with what was carried into it, on which all that follows depends.

    That is, on ``g.rho`` from the block time, the probability that the unit
    is in a repair after a failure before it (``wait``), and that what began
    at an exact time before it, a replacement or what the unit started in,
    is still going on (``begun``, to which the replacement due at the block
    time is added); ``held`` is the integral of the two. The unit is put
    into service once they are over.

    ``cycle``: through one cycle, from a replacement at 0 to the next
    (``_over_a_cycle``). A block time at which the unit is up ends it: what
    follows is given that it is down there.

    ``switch``, ``(k, at, new)``: in the ``k``-th interval (whose grid
    has its renewals, ``starts``) the units put into service from ``at``
    after its start have the life of grid ``new`` (on the same points).
    The interval's values are its own life's, less what the units of the
    new life started from ``at`` (``_switched_starts``) would bring with
    the old life, plus what they bring with the new: exact, the renewal
    equations being linear in their starts, and nothing at all to the
    same life."""
    from scipy.signal import fftconvolve

    due: dict = {}
    previous = None
    going = 1.0
    wait = begun = held = density = np.empty(0)
    for index, g in enumerate(grids):
        steps, h = g.steps, g.h
        if previous is not None:
            wait, held = _carry(wait, held, density, previous)
            begun = _later(begun, previous)
            wait, begun, held = _onto(wait, begun, held, previous, g)
        elif head is not None:
            wait, begun, held = _head_start(head, g)
        else:
            wait = begun = held = np.zeros(g.length + 1)
        # Replaced if it is up at this block time (at 0, from new, it is put
        # into service instead, or replaced, at the start of a cycle).
        down = float(wait[0] + begun[0])
        replaced = 1.0 - down
        if previous is None and head is None and not cycle:
            replaced = 0.0
        begins = replaced
        if cycle and previous is not None:
            begins = 0.0
            going *= down
            if going == 0.0:
                return
            wait, begun, held = wait / down, begun / down, held / down
        carried = np.array([wait, begun])
        if id(g) not in due:
            # A replacement that starts at the interval's start: the
            # probability that it is still going on, and its integral.
            due[id(g)] = g.replace.lasts(g.rho), g.replace.in_progress(g.rho)
        going_on, its_time = due[id(g)]
        begun = begun + begins * going_on
        held = held + begins * its_time
        w = _masses(1.0, wait + begun, held, steps, h)
        failed = wait[: steps + 1] + fftconvolve(w, g.D)[: steps + 1]
        # Failures in each cell of this interval, from the units put into
        # service in it, and their running count over the interval.
        density = _failing(w, g.N, h)
        if switch is not None and index == switch[0]:
            _, at, new = switch
            b = _switched_starts(w, g, at)
            failed = failed + fftconvolve(b, new.D - g.D)[: steps + 1]
            density = density + _failing(b, new.N - g.N, h)
        failures = np.concatenate([[0.0], np.cumsum(density * h)])
        yield _Interval(g, failed, replaced, failures, going=going), carried
        previous = g


def block_cycle(
    life, repair, duration, interval: float, node=None
) -> BlockCycle:
    """The regeneration cycle of a component under block replacement, and
    its values over an interval in the long run.

    Parameters
    ----------
    life : surpyval model
        The time to failure: parametric, with a density (no dead-on-arrival
        units), perhaps with units that never fail.
    repair : surpyval model
        The time to repair (an ``ExactEventTime`` for a fixed time, at 0
        for instant repair). Every repair must end.
    duration : surpyval model or None
        The time a replacement takes, or None for none.
    interval : float
        The block interval ``T``.
    node : Hashable, optional
        The component's name, for the error messages.

    Returns
    -------
    BlockCycle

    Raises
    ------
    NotImplementedError
        If a model is not one of those, or the repairs or replacements
        take too long, compared with the interval, for the grid.
    """
    g = _grid(life, repair, duration, interval, node)
    return _over_a_cycle(
        _followed(repeat(g), cycle=True),
        _unchanged,
        f"Component {node!r}: under block replacement it is so rarely up at "
        "a block time",
    )


def plan_availability(
    life,
    repair,
    duration,
    lengths,
    node=None,
    head: Optional[BlockHead] = None,
    last_like: Optional[float] = None,
    lives: Optional[list] = None,
    durations: Optional[list] = None,
    switch: Optional[tuple] = None,
) -> list:
    """The point availability of a component replaced at the times of a
    plan (if it is up at them), stretch by stretch: a ``BlockAvailability``
    of one interval for each of ``lengths``, the times from one of the
    plan's times (or 0, or the end of a ``head``) to the next.

    The unit is followed as ``block_availability`` follows it, each
    stretch on a grid of its own length (stretches of one length share
    theirs, so that equal stretches are block replacement on that period,
    to rounding), with what is carried from one into the next (the
    repairs and replacements still going on) put onto the next one's grid
    (see ``_onto``). Every stretch but the first from new starts with the
    replacement of the unit if it is up.

    Parameters
    ----------
    life, repair, duration, node, head
        As for ``block_availability``.
    lengths : sequence of float
        Each stretch's length, positive.
    last_like : float, optional
        For a last stretch that ends at no time of the plan (the one after
        its last time, as long as it is asked for): the length of a
        stretch whose grid's step it takes, so that it is followed as
        finely however long it is (up to ``_MAX_LAST_STEPS`` steps).
    lives : list, optional
        Each stretch's life, where the units put into service in it have
        another than ``life`` (after an upgrade); by default ``life`` in
        every stretch.
    durations : list, optional
        The time the replacement that starts each stretch takes, where
        they differ (a unit renewed at several shutdowns, each of its own
        length); by default ``duration`` for every stretch.
    switch : tuple, optional
        ``(k, at, life)``: in the ``k``-th stretch, the units put into
        service from ``at`` after its start have ``life`` (an upgrade
        that keeps the unit in service; the later stretches' ``lives``
        are then that life). By default none.

    Returns
    -------
    list of BlockAvailability

    Raises
    ------
    NotImplementedError
        As ``block_cycle`` does, for a stretch.
    """
    if lives is None:
        lives = [life] * len(lengths)
    if durations is None:
        durations = [duration] * len(lengths)
    made: dict = {}
    keys: list = [
        (length, id(own), id(taken))
        for length, own, taken in zip(lengths, lives, durations)
    ]
    for k, (length, own) in enumerate(zip(lengths, lives)):
        if keys[k] in made:
            continue
        steps = None
        if last_like is not None and k == len(lengths) - 1:
            wanted = _steps(own, last_like) * length / last_like
            steps = int(np.clip(np.ceil(wanted), _MIN_STEPS, _MAX_LAST_STEPS))
        made[keys[k]] = _grid(
            own, repair, durations[k], length, node, steps=steps
        )
    switched = None
    if switch is not None:
        k, at, new_life = switch
        # Its own grid, with the renewals the switch splits.
        old = made[keys[k]]
        grid = _grid(
            lives[k],
            repair,
            durations[k],
            lengths[k],
            node,
            True,
            steps=old.steps,
        )
        new = _grid(
            new_life, repair, durations[k], lengths[k], node, steps=old.steps
        )
        keys[k] = (keys[k], "switch")
        made[keys[k]] = grid
        switched = (k, float(at), new)
    grids = (made[key] for key in keys)
    return _stretches(_followed(grids, head, switched), head)


def block_availability(
    life,
    repair,
    duration,
    interval: float,
    horizon: float,
    node=None,
    head: Optional[BlockHead] = None,
) -> BlockAvailability:
    """The point availability of a component new at 0 under block
    replacement, over ``[0, horizon]``, or until it repeats from one
    interval to the next.

    The unit is followed interval by interval as in ``block_cycle``, but
    over all its intervals rather than one cycle's: each block time at
    which it is up starts a replacement, and the next interval starts with
    that as well as the repairs and replacements carried into it. In each
    interval, the unit is down at ``s`` if it is still to be put into
    service (for the first time after the interval's start), or has been
    and is in a repair after a failure since: the probability of the first,
    plus the convolution of its starts with the probability ``D`` of the
    second. The replacement due at the interval's start is kept out of the
    grid: it starts at the block time exactly, so the probability that it
    is still going on is exact at any time however short it is.

    It has settled once an interval starts as the last did: with the same
    repairs and replacements carried into it, which is all that the rest
    depends on.

    Started from a state rather than new, the unit reaches its first block
    time as ``head`` says, and the intervals are followed from there: the
    first starts with the replacement of the unit if it is up, and the
    repairs going on (see ``_head_start``).

    Parameters
    ----------
    life, repair, duration, interval, node
        As for ``block_cycle``.
    horizon : float
        The last time the availability is needed at (from the first block
        time, after a ``head``); ``inf`` to follow it until it settles (into
        its long-run cycle).
    head : BlockHead, optional
        How the unit reaches its first block time, started from a state;
        by default None: new at 0, a block time.

    Returns
    -------
    BlockAvailability

    Raises
    ------
    NotImplementedError
        As ``block_cycle`` does, or if the availability has not settled
        into repeating within the intervals the grid can keep.
    """
    g = _grid(life, repair, duration, interval, node)
    return _over_time(
        _followed(repeat(g), head),
        _unchanged,
        horizon,
        g,
        head,
        f"Component {node!r}: under block replacement its availability from "
        "new",
    )
