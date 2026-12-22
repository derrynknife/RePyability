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
from typing import Callable, List, NamedTuple, Optional, Tuple

import numpy as np

from ._model_utils import (
    MODEL_ERRORS,
    distribution_name,
    model_mean,
    never_fails,
)
from ._point_availability import _cell_integrals, knots, on_grid

_GAUSS = np.polynomial.legendre.leggauss(8)

#: A cycle is followed, one block interval after another, until the
#: probability that it has not ended is below this.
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
#: The most values ``block_availability`` keeps (intervals times grid
#: points), and the change from one interval to the next, relative to the
#: values, below which it has settled into repeating (see ``_unchanged``).
_MAX_VALUES = 2**22
_SETTLED = 1e-12
_UNSUPPORTED = "Estimate them by simulation, with availability() or cost()."


class BlockCycle(NamedTuple):
    """A regeneration cycle under block replacement: its mean up time, mean
    length and mean number of failures (one replacement per cycle), and the
    long-run profiles over a block interval, which is what components
    replaced at the same block times share.

    ``phase`` is a grid over one interval, ``[0, T]``; ``availability`` the
    long-run probability that the unit is up in each cell between its
    points (at the cell's middle); ``failure_rate`` its long-run failure
    intensity in each cell; and ``before`` and ``after`` the probabilities
    that it is up just before and just after a block time."""

    up: float
    length: float
    failures: float
    phase: np.ndarray
    availability: np.ndarray
    failure_rate: np.ndarray
    before: float
    after: float
    #: The mean over each cell of ``phase`` of the probability that the unit
    #: is in a replacement, begun at that block time or an earlier one:
    #: down as planned.
    planned: np.ndarray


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


def _replacing(g: _Grid) -> np.ndarray:
    """The mean over each cell of an interval of the probability that a
    replacement is going on, begun with probability 1 at its start and at
    that of every interval before it: from its survival function's
    integral, over as many intervals as it may take."""
    cells = np.diff(g.replace.in_progress(g.rho)) / g.h
    return np.bincount(np.arange(len(cells)) % g.steps, cells, g.steps)


def replacing_at(duration, interval: float, phase: np.ndarray) -> np.ndarray:
    """The probability that a replacement is going on a time ``phase`` into
    an interval, one begun with probability 1 at its start and at that of
    every interval before it, from how long one takes (``duration``, None
    for no time): what ``_replacing`` gives the means of."""
    time = _Duration(duration, "replacement", None)
    out = np.zeros(np.shape(phase))
    for before in range(int(time.tail() // interval) + 1):
        out += time.sf(phase + before * interval)
    return out


def replacement_ends(duration, interval: float) -> np.ndarray:
    """Where in an interval ``replacing_at`` steps or bends: where a
    replacement of a fixed length ends, or the quantiles of its time."""
    time = _Duration(duration, "replacement", None)
    if time.fixed is None:
        ends = knots(time.model)
    else:
        ends = np.array([time.fixed])
    return np.unique(np.mod(ends, interval))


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


def block_cycle(
    life, repair, duration, interval: float, node=None
) -> BlockCycle:
    """The regeneration cycle of a component under block replacement.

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
        The cycle's mean up time, mean length and mean number of failures.

    Raises
    ------
    NotImplementedError
        If a model is not one of those, or the repairs or replacements
        take too long, compared with the interval, for the grid.
    """
    from scipy.signal import fftconvolve

    g = _grid(life, repair, duration, interval, node)
    steps, h, T, rho = g.steps, g.h, g.interval, g.rho

    # Put into service in the first interval once the replacement that
    # starts the cycle is done.
    wait, held = g.replace.lasts(rho), g.replace.in_progress(rho)

    cycle = failures = 0.0
    going = 1.0
    # Up in the middle of each cell of an interval, at its end, and failures
    # in each cell, summed over the intervals of a cycle.
    A_middle = 0.5 * (g.A[1:] + g.A[:-1])
    up_at = np.zeros(steps)
    up_at_end = 0.0
    failing = np.zeros(steps)
    for block in range(_MAX_INTERVALS):
        w = _masses(going, wait, held, steps, h)
        failures += float(w @ g.N[::-1])
        cycle += (block + 1) * T * float(w @ g.A[::-1])
        up_at += fftconvolve(w[:steps], A_middle)[:steps]
        up_at_end += float(w @ g.A[::-1])
        # Failures in each cell of this interval, from the units put into
        # service in it.
        density = _failing(w, g.N, h)
        failing += density

        # Carried into the next interval: what had not started by this
        # interval's end, and the repairs still going on at it.
        wait, held = _carry(wait, held, density, g)
        going = float(wait[0])
        if going < _TAIL:
            break
    else:
        raise NotImplementedError(
            f"Component {node!r}: under block replacement it is so rarely "
            "up at a block time that a cycle could not be followed to its "
            f"end. {_UNSUPPORTED}"
        )
    # Per interval, in the long run: the sums over a cycle's intervals over
    # the mean number of intervals in a cycle.
    intervals = cycle / T
    before = min(1.0, up_at_end / intervals)
    return BlockCycle(
        cycle - failures * g.fix.mean() - g.replace.mean(),
        cycle,
        failures,
        g.grid,
        np.clip(up_at / intervals, 0.0, 1.0),
        np.maximum(failing / intervals, 0.0),
        before,
        before * float(g.replace.cdf(np.zeros(1))[0]),
        _replacing(g) / intervals,
    )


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
    the grid ``g``: its row of a ``BlockAvailability``."""

    g: _Grid
    failed: np.ndarray
    replaced: float
    failures: np.ndarray
    inspected: Optional[float] = None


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
        begun = tuple(one for one in begun if one.since < one.time.tail())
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


def _head_start(head, g: _Grid):
    """What is carried into the first interval after ``head`` (see
    ``block_availability``), as from one to the next (see ``_followed``):
    the repairs going on at the block time, of the failures before it, in
    cells of the grid's step back from it (each taken at a constant density,
    the repair integrated exactly over the cell, as ``_carry`` takes them);
    what the unit was in at the start; and the integral of the two."""
    from scipy.signal import fftconvolve

    h, length, rho = g.h, g.length, g.rho
    cells = max(1, int(np.ceil(head.length / h - 1e-9)))
    edges = np.maximum(head.length - h * np.arange(cells + 1), 0.0)
    counts = np.asarray(head.failures(edges), dtype=float)
    late = np.maximum(counts[:-1] - counts[1:], 0.0) / h
    wait = np.zeros(length + 1)
    if g.fix.fixed != 0.0:
        wait = fftconvolve(
            g.in_repair[: cells + length], late[::-1], mode="valid"
        )[: length + 1]
        wait = np.clip(wait, 0.0, 1.0)
    begun, held = np.zeros(length + 1), _running(wait, h)
    for one in _begun_before(head):
        begun = begun + one.lasts(rho)
        held = held + one.in_progress(rho)
    return wait, begun, held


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


def _followed(grids, head: Optional[BlockHead], switch=None):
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
        # into service instead).
        replaced = 0.0
        if previous is not None or head is not None:
            replaced = 1.0 - float(wait[0] + begun[0])
        carried = np.array([wait, begun])
        if id(g) not in due:
            # A replacement that starts at the interval's start: the
            # probability that it is still going on, and its integral.
            due[id(g)] = g.replace.lasts(g.rho), g.replace.in_progress(g.rho)
        going_on, its_time = due[id(g)]
        begun = begun + replaced * going_on
        held = held + replaced * its_time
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
        yield _Interval(g, failed, replaced, failures), carried
        previous = g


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
    from itertools import repeat

    g = _grid(life, repair, duration, interval, node)
    steps = g.steps
    most = max(3, _MAX_VALUES // (steps + 1))
    # An infinite horizon: until it settles, for its long-run cycle.
    count = (
        int(np.floor(horizon / g.interval)) + 1
        if np.isfinite(horizon)
        else most + 1
    )
    intervals: List[_Interval] = []
    settled = False
    last = np.empty(0)
    for each, carried in _followed(repeat(g, count), head):
        if len(intervals) >= 2 and _unchanged(carried, last):
            settled = True
            break
        if len(intervals) == most:
            raise NotImplementedError(
                f"Component {node!r}: under block replacement its "
                f"availability from new has not settled after {most} "
                "intervals, as far as the grid can follow it. "
                f"{_UNSUPPORTED}"
            )
        intervals.append(each)
        last = carried
    return _availability(intervals, settled, _begun_before(head))
