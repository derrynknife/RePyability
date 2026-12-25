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
expected failures ``N(x)`` and probability of being in a repair ``D(x)``, a
time ``x`` after it was put into service, are those of a unit that nothing
maintains, read from that unit's curve (``_curves._new_unit_curve``), and
the units put into service after a repair by then are ``N(x) - D(x)``. A
repair still going on at a block time carries the unit into the next
interval, where it starts as new once the repair is done. The cycle ends at
the first block time at which the unit is up.

Over time and through a cycle the unit is followed by the same steps, from
one block time to the next (``_followed``): over time a block time at which
it is up starts its replacement; through a cycle it ends the cycle, and what
follows is given that the cycle goes on. Each of its long-run values over an
interval is the sum of the cycle's intervals' over their mean number, which
gives the interval that repeats in the long run too (``BlockCycle.settled``).

A unit put into service may be dead on arrival. Where repairs take no time
the next is put in at once, until one works, so all of this is of the units
that work as they are put in, by the life they have (``_from_zero.working``).
The others are counted as the events are read (``BlockCurve.events``): as
many for each unit that works, on average, as their odds.

A small probability of being down keeps its digits: it is worked out as
itself, never as one less the probability of being up. A unit is down if it
is still to be put into service, or has failed since and is in a repair, and
each part is a sum of positive terms.

Everything is computed on a grid of step ``h``. An integral against a
distribution uses the distribution's exact increments over each grid cell
(from its CDF, or from the integral of its survival function), so atoms
(instant or fixed-length repairs and replacements) and densities that are
infinite at 0 are handled. Where units are put into service within an
interval, at times that vary, is kept as masses on the grid points, each
spread over the two nearest so that its mean is kept, and their failures as
a mass in each cell and how it leans across it (``_failing``). The error
falls as ``h ** 2``.

What happens within a step is not lost: a repair may take far less than one,
so the values bend sharply just after a block time, as the repairs under way
at it end and the units replaced at it (or a known time after) start to
fail. Those bends are known apart from the grid (``_point_availability.
Bends``): the units put into service at a time known go by their own curve,
fine from its start, and what is left of the repairs by their own
distribution. Between the grid's points only the rest is read on a parabola
(``BlockCurve``).
"""

import math
from functools import cached_property
from itertools import repeat
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from ._common import _cdf_from
from ._from_zero import some_dead, working
from ._model_utils import (
    MODEL_ERRORS,
    before_nudge,
    distribution_name,
    is_mixture,
    model_mean,
    never_fails,
)
from ._point_availability import (
    Bends,
    BlockCurve,
    First,
    Lasting,
    Own,
    Remaining,
    Survival,
    _cell_integrals,
    _cell_means,
    _survival_weights,
    _time_range,
    block_place,
    knots,
    on_grid,
)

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


def _over_cells(values: np.ndarray, h: float) -> np.ndarray:
    """The integral of ``values``, on points ``h`` apart, over each cell
    between them, read there as a ``BlockCurve`` reads them."""
    return h * _cell_means(values)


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
        elif distribution_name(model) is None and not is_mixture(model):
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

    @cached_property
    def law(self) -> Survival:
        """Its survival function, with its CDF worked out as itself."""
        return Survival(self.sf, self.cdf)

    @cached_property
    def least(self) -> float:
        """The least time that it takes (0, if some are over at once)."""
        if self.fixed is not None:
            return self.fixed
        return _time_range(self.law, knots(self.model))[0]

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
        """The integral of ``P(duration > v)``, the time it is expected to
        run, over each cell of the grid ``edges``: each split at the
        duration's quantiles, as it may be far shorter than a cell."""
        if self.fixed is not None:
            return np.diff(np.minimum(edges, self.fixed))
        return _cell_integrals(self.sf, edges, knots(self.model))


def live_units(life, repair, node, interval: float) -> Tuple[Any, float]:
    """The life of a component's units that work as they are put in, and the
    share of the others, dead on arrival, which the values are worked out
    from; or raise, if they do not cover its ``life``, with its ``repair``."""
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
    if _Duration(repair, "repair", node).fixed == 0.0:
        return working(life)
    if some_dead(life, interval):
        raise NotImplementedError(
            f"Component {node!r}: some of its units are dead on arrival "
            "(f0 > 0, or lives that would end before 0), which the exact "
            "block-replacement values do not cover where a repair takes "
            f"time. {_UNSUPPORTED}"
        )
    return life, 0.0


def _steps(
    life,
    interval: float,
    replace: Optional[_Duration] = None,
    longest: float = math.inf,
) -> int:
    """Grid steps per block interval: enough to resolve the lives, none
    longer than ``longest``, and so that a replacement of a fixed length
    (``replace``) ends at one of the grid's points, where the units put into
    service then start, if it and the interval are whole multiples of a time
    that long (``on_grid``)."""
    life, _ = working(before_nudge(life))
    p = 1.0 - never_fails(life)
    quartiles = np.ravel(life.qf(np.array([0.25 * p, 0.75 * p])))
    spread = float(quartiles[1] - quartiles[0])
    if not np.isfinite(spread) or spread <= 0.0:
        steps = _MAX_STEPS
    else:
        step = min(spread / _STEPS_PER_SPREAD, longest)
        steps = int(np.clip(np.ceil(interval / step), _MIN_STEPS, _MAX_STEPS))
    end = math.fmod(replace.fixed or 0.0, interval) if replace else 0.0
    aligned = interval / on_grid(interval / steps, end, interval)
    whole = round(aligned)
    return whole if abs(aligned - whole) <= 1e-9 * whole else steps


def _masses(
    total: float, still: np.ndarray, held: np.ndarray, steps: int, h: float
) -> np.ndarray:
    """Where a unit is put into service in a block interval, as masses on the
    interval's grid points: ``total`` is the probability that it is to be,
    ``still`` that on the grid that it still is, and ``held`` the integral of
    ``still`` over each cell. Each part of the distribution goes to the two
    nearest grid points, so its mean is kept; at the interval's end only the
    part before it counts (the rest belongs to the next interval)."""
    w = np.empty(steps + 1)
    w[0] = total - held[0] / h
    w[1:steps] = -np.diff(held[:steps]) / h
    w[steps] = held[steps - 1] / h - still[steps]
    return w


def _failing(counts: np.ndarray) -> np.ndarray:
    """The failures in each cell of a grid, by the expected number of them by
    each of its points (``counts``), and how they lean across it, a row each:
    their density in a cell is ``rise + lean (2 x - 1)`` a step, ``x`` of the
    way across it, with the slope the cells either side give it (never below
    0)."""
    rise = np.maximum(np.diff(counts), 0.0)
    if len(rise) < 3:
        return np.array([rise, np.zeros(len(rise))])
    lean = 0.5 * np.gradient(rise, edge_order=2)
    return np.array([rise, np.clip(lean, -rise, rise)])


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

    def left(self) -> float:
        """The probability that it is still going on at the start."""
        return float(self.lasts(np.zeros(1))[0])

    def over(self) -> bool:
        """Whether it is all but surely over at the start: still going on
        with no more than 1e-12 of the chance that it was begun (for one
        known to be going on then, that it is)."""
        return self.left() <= 1e-12 * min(self.chance, 1.0)

    def in_progress(self, s: np.ndarray) -> np.ndarray:
        """How long it is expected to go on in each cell of ``s``, a grid
        from the start."""
        return self.chance * self.time.in_progress(self.since + s)


#: A unit put into service as new at the start: as one is that has just been
#: replaced in no time, which a block time then finds down.
_NEW = Begun(1.0, 0.0, _Duration(None, "replacement", None), True)


class _Down(NamedTuple):
    """What a unit that is down as a block time is taken is in, on which all
    that follows depends. On the points ``rho`` of a ``_Grid``, from the block
    time: ``wait``, the probability that it is still in a repair after a
    failure before it; ``going``, in a repair or a replacement of a varying
    length begun at an exact time before the last; and ``held``, the integral
    of the two over each cell between the points (not from the first to each:
    where a unit is put into service is told by the cells' differences, which
    the rounding of a long repair's running total would drown). ``rate`` is the
    rate of its failures just before the block time and the slope of it there
    (see ``Bends``), and ``begun`` what else began at an exact time: at the
    last, or of a length known. ``lasting`` is the part of ``wait`` that ends
    faster than the grid may follow, where the interval before had a finer
    one."""

    wait: np.ndarray
    going: np.ndarray
    held: np.ndarray
    rate: np.ndarray
    begun: Tuple[Begun, ...] = ()
    lasting: Optional[Lasting] = None

    @classmethod
    def none(cls, g: "_Grid") -> "_Down":
        """A unit that is not down."""
        nothing = np.zeros(g.length + 1)
        return cls(nothing, nothing, nothing[1:], np.zeros(2))

    @classmethod
    def new(cls, g: "_Grid") -> "_Down":
        """A unit put into service as new at the block time."""
        return cls.none(g)._replace(begun=(_NEW,))

    def chance(self) -> float:
        """The probability that it is down as the block time is taken."""
        left = sum(one.left() for one in self.begun)
        return float(self.wait[0] + self.going[0]) + left

    def given(self, chance: float) -> "_Down":
        """The same, given what has ``chance``."""
        begun = (o._replace(chance=o.chance / chance) for o in self.begun)
        wait, going, held, rate = (values / chance for values in self[:4])
        return _Down(wait, going, held, rate, tuple(begun))

    def replaced(self, chance: float, time: _Duration) -> "_Down":
        """The same, once the block time has been taken: replaced there with
        probability ``chance``, which takes ``time``."""
        if chance <= 0.0:
            return self
        now = Begun(chance, 0.0, time, True)
        return self._replace(begun=self.begun + (now,))

    def at(self, g: "_Grid") -> np.ndarray:
        """The probability that it is in a repair after a failure, and in what
        began at an exact time, at each of ``g.rho``: a row for each."""
        begun = sum((g.going_on(one)[0] for one in self.begun), self.going)
        return np.array([self.wait, begun])

    def later(self, g: "_Grid", fails: np.ndarray) -> "_Down":
        """What it is in at the end of the interval of ``g``, from this just
        after its start: with the repairs of the failures in each of its
        cells, ``fails`` (see ``_failing``)."""
        wait, held, rate = g.under_repair(fails)
        wait = wait + _later(self.wait, g)
        held = held + _later(self.held, g)
        going, begun = _later(self.going, g), []
        for one in self.begun:
            one = one.later(g.interval)
            if one.over():
                continue
            if one.time.fixed is not None:
                begun.append(one)
                continue
            lasts, its_time = g.going_on(one)
            going, held = going + lasts, held + its_time
        return _Down(wait, going, held, rate, tuple(begun))

    def onto(self, g: "_Grid", other: "_Grid") -> "_Down":
        """The same on the points of the grid ``other``, from those of ``g``:
        between them linear, but for what bends there (see ``Bends``), and
        past the last none left. On a coarser one it may end faster than
        the points tell, so what is on the finer goes with it
        (``Lasting``)."""
        if other is g:
            return self
        bent, its_time = g.ending(self.rate)
        rest = self.wait - bent
        its_rest = np.append(0.0, np.cumsum(self.held - its_time))
        wait = np.interp(other.rho, g.rho, rest, right=0.0)
        held = np.diff(np.interp(other.rho, g.rho, its_rest))
        lasting = None
        still = self.wait + self.going
        if other.h > g.h and still[0] > 0.0:
            lasting = Lasting(g.rho, rest, still)
        bent, its_time = other.ending(self.rate)
        return self._replace(
            wait=wait + bent,
            going=np.interp(other.rho, g.rho, self.going, right=0.0),
            held=held + its_time,
            lasting=lasting,
        )


class _Passed(NamedTuple):
    """A unit's block interval, from what it was in at its start: the
    probability that it is in a repair after a failure (``failed``, at the
    points of the grid) and its expected failures in each cell between them
    (``fails``, see ``_failing``); the units put into service at exact times,
    with their chances (``starts``), and just before the interval the rate,
    and its slope, of the failures there are no more of in it (``rate``),
    which bend its values between the points (see ``Bends``); and ``put_in``,
    the masses on the points of the units put into service as all else it was
    in ends."""

    failed: np.ndarray
    fails: np.ndarray
    starts: Dict[Union[Own, Lasting], float]
    rate: np.ndarray
    put_in: np.ndarray


class _Grid:
    """What a unit under block replacement is followed on: the grid over a
    block interval (``steps`` of ``h``) and the ``length + 1`` points ``rho``
    after its start that a repair or replacement can reach.

    ``new`` is the curve of a unit put into service as new
    (``_curves._new_unit_curve``; by default worked out over the interval):
    ``D`` is its probability of being in a repair at the grid's points,
    ``fails`` its failures in each cell (see ``_failing``), and ``renewals``
    the units put into service in each cell after its repairs.
    ``under_way`` is the chance that the repair of a failure in a cell, so
    many cells before, is under way: of one at a constant density in the
    cell, and what a lean across it adds, a row each. ``left`` is what is left
    of a repair from each time on (``Remaining``).

    ``life`` is that of the units that work as they are put in, and ``dead``
    the share of the others (see ``live_units``).

    ``switch``, ``(at, other)``: the units put into service from ``at`` after
    the interval's start have the life of the grid ``other``, on the same
    points. Its step is ``longest`` at most, unless its ``steps`` are
    given."""

    def __init__(
        self,
        life,
        repair,
        duration,
        interval: float,
        node=None,
        dead: float = 0.0,
        steps: Optional[int] = None,
        new=None,
        longest: float = math.inf,
    ):
        self.life, self.node, self.dead = life, node, dead
        self.switch: Optional[Tuple[float, "_Grid"]] = None
        self.fix = fix = _Duration(repair, "repair", node)
        self.replace = replace = _Duration(duration, "replacement", node)
        self.interval = T = float(interval)
        self.steps = steps = steps or _steps(life, T, replace, longest)
        self.h = h = T / steps
        self.grid = h * np.arange(steps + 1)
        self.grid[-1] = T
        # How far the repairs and replacements that carry a unit from one
        # interval into the next can reach.
        reach = max(fix.tail(), replace.tail())
        length = int(np.ceil(reach / h)) + steps + 2 if reach < np.inf else 0
        if not 0 < length + steps <= _MAX_GRID:
            raise NotImplementedError(
                f"Component {node!r}: its repairs or replacements can take "
                "far longer than its block interval, too long to follow on "
                "the grid of the exact block-replacement values. "
                f"{_UNSUPPORTED}"
            )
        self.length = length
        long_grid = h * np.arange(length + steps + 1)
        # The block times on it to the last bit, so that a time that ends at
        # one does (see ``_Duration.lasts``).
        long_grid[::steps] = T * np.arange(len(long_grid[::steps]))
        self.rho = long_grid[: length + 1]
        splits = knots(fix.model)
        self.left = Remaining(fix.sf, splits)
        # Integrated finely enough that the repairs under way at a block time
        # are those ``left`` gives to rounding: what is left of them long
        # after it is a small part of them.
        fine = np.linspace(splits[:-1], splits[1:], 4, endpoint=False)
        splits = np.union1d(splits, fine)
        flat, slope, _ = _survival_weights(fix.sf, long_grid, splits)
        self.under_way = np.array([flat, 2.0 * slope])
        self._left_at_rho = self.left(self.rho)
        self.new = self._unit(T) if new is None else new
        failures = self.new.events(self.grid)["failures"]
        self.D = self.new.failed_at(self.grid)
        self.fails = _failing(failures)
        # How far the means of the two over each cell are from those of the
        # lines between the points.
        ends = np.array([self.D, failures])
        inside = 0.5 + np.array([[-0.5], [0.5]]) / math.sqrt(3.0)
        inside = (self.grid[:-1] + h * inside).ravel()
        means = np.array(
            [self.new.failed_at(inside), self.new.events(inside)["failures"]]
        )
        means = means.reshape(2, 2, steps).mean(axis=1)
        self.bent = means - 0.5 * (ends[:, 1:] + ends[:, :-1])
        self.renewals = np.diff(failures - self.D)
        self._own: dict = {}
        self._going_on: dict = {}

    @property
    def odds(self) -> Tuple[Tuple[float, float], ...]:
        """How many units are dead on arrival for each that works, of those
        put in from each time after the interval's start: ``(time,
        odds)``."""
        own = ((0.0, self.dead / (1.0 - self.dead)),)
        if self.switch is None:
            return own
        at, other = self.switch
        return own + ((at, other.dead / (1.0 - other.dead)),)

    def _unit(self, length: float, after: float = 0.0, first=None):
        """The curve over ``length`` of a unit put into service as new
        ``after`` the interval's start, or that is ``first`` there."""
        from ._curves import _new_unit_curve

        life, switch = self.life, None
        if self.switch is not None:
            at, other = self.switch
            if at <= after:
                life = other.life
            else:
                switch = at - after, other.life
        return _new_unit_curve(
            life, self.fix.model, length, self.node, first, switch
        )

    def own(self, one: Begun) -> Tuple[float, Own, np.ndarray, np.ndarray]:
        """The units put into service in the interval once ``one`` is over:
        the chance of them, themselves, and of each one the probability of
        being in a repair at the grid's points and the failures in each cell.
        After a time known, they start then; after one that varies, their
        curve starts with what is left of it."""
        time, since = one.time, one.since
        if (time, since) not in self._own:
            left = 1.0
            if time.fixed is not None:
                after = time.fixed - since
                curve = self.new
                if self.switch is not None:
                    curve = self._unit(self.interval, after)
                own = Own(after, curve)
            else:
                if since > 0.0:
                    left = float(time.sf(np.array([since]))[0])
                splits = knots(time.model) - since
                first = First(
                    down_sf=Survival(
                        lambda s: time.sf(since + s) / left,
                        _cdf_from(time.model, since, new=since == 0.0),
                    ),
                    down_splits=splits[splits > 0.0],
                    maintenance=True,
                )
                own = Own(0.0, self._unit(self.interval, first=first))
            self._own[time, since] = (
                left,
                own,
                own.failed(self.grid),
                _failing(own.failures(self.grid)),
            )
        left, own, failed, fails = self._own[time, since]
        return one.chance * left, own, failed, fails

    def going_on(self, one: Begun) -> Tuple[np.ndarray, np.ndarray]:
        """The probability that ``one`` is still going on at each of ``rho``
        after the interval's start, as what is due then finds it, and its
        integral over each cell between them."""
        key = one.time, one.since
        if key not in self._going_on:
            whole = one._replace(chance=1.0)
            self._going_on[key] = (
                whole.lasts(self.rho),
                whole.in_progress(self.rho),
            )
        lasts, its_time = self._going_on[key]
        return one.chance * lasts, one.chance * its_time

    def repairing(self, fails: np.ndarray) -> np.ndarray:
        """The probability that the repair of a failure is under way, of the
        failures ``fails`` in each cell of a step (see ``_failing``), at the
        grid's points from the first cell's start on, as far as one can last
        past the last."""
        from scipy.signal import fftconvolve

        out = np.zeros(fails.shape[1] + self.length + 1)
        if self.fix.fixed != 0.0 and fails.any():
            going = fftconvolve(self.under_way, fails, axes=1).sum(axis=0)
            out[1:] = np.maximum(going[: len(out) - 1], 0.0)
        return out

    def ending(self, rate: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Of failures at a ``rate`` (and its slope) before a block time: the
        probability that the repair of one is under way at each of ``rho``
        after it, and its integral over each cell between them (see
        ``Bends``)."""
        first, second, third = self._left_at_rho
        return (
            rate[0] * first - rate[1] * second,
            rate[1] * np.diff(third) - rate[0] * np.diff(second),
        )

    def under_repair(self, fails: np.ndarray):
        """Of the failures ``fails`` in each cell of a step up to a block time
        (see ``_failing``): the probability that the repair of one is under
        way at each of ``rho`` after it, its integral over each cell between
        them, and the rate of the failures just before the block time, with
        its slope there."""
        wait, held = np.zeros(self.length + 1), np.zeros(self.length)
        rate = np.zeros(2)
        cells = fails.shape[1]
        if self.fix.fixed != 0.0 and cells:
            wait = self.repairing(fails)[cells:]
            rate = _rate(fails, -1, self.h)
            bent, bent_time = self.ending(rate)
            held = bent_time + _over_cells(wait - bent, self.h)
        return wait, held, rate

    def follow(
        self, down: _Down, kept: Optional[np.ndarray] = None
    ) -> _Passed:
        """A unit's interval, from ``down``, what it is in just after its
        start, a replacement there included; or it is up there and stays in
        service, its failures ``kept`` in each cell of the interval (see
        ``_failing``).

        The units put into service at exact times, or after what began at one
        and takes a varying time, each have their own curve (``own``). All
        others follow the repairs under way at the start and those of the
        units kept: masses on the grid's points, each with a new unit's values
        from then."""
        from scipy.signal import fftconvolve

        steps, h = self.steps, self.h
        failed = down.wait[: steps + 1]
        still = failed + down.going[: steps + 1]
        fails, rate = np.zeros((2, steps)), down.rate
        put_in = _masses(still[0], still, down.held, steps, h)
        coming = still[:-1] - still[1:]
        starts: Dict[Union[Own, Lasting], float] = {}
        # Those in what ends faster than the grid may follow, on their own.
        spread = put_in
        if down.lasting is not None:
            spread, coming = np.zeros(steps + 1), np.zeros(steps)
            chance = float(down.lasting.still[0])
            own = Own(
                0.0, self._unit(self.interval, first=down.lasting.first())
            )
            starts = {down.lasting: 1.0, own: chance}
            failed = failed + chance * own.failed(self.grid)
            fails = fails + chance * _failing(own.failures(self.grid))
        if kept is not None and kept.any():
            mending = self.repairing(kept)[: steps + 1]
            back = np.append(0.0, np.cumsum(kept[0])) - mending
            failed = failed + mending
            after = _masses(0.0, -back, -_over_cells(back, h), steps, h)
            put_in, spread = put_in + after, spread + after
            coming = coming + np.diff(back)
            # The failures of those kept go on past the start.
            fails, rate = fails + kept, rate - _rate(kept, 0, h)

        def add(masses: np.ndarray, D: np.ndarray, each: np.ndarray) -> None:
            nonlocal failed, fails
            if masses.any():
                failed = failed + fftconvolve(masses, D)[: steps + 1]
                theirs = fftconvolve(masses[None, :-1], each, axes=1)
                fails = fails + theirs[:, :steps]

        add(spread, self.D, self.fails)
        if coming.any():
            # (As masses on the points, they have a new unit's values on a
            # line across each cell: they come all through it.)
            bent = fftconvolve(coming[None], self.bent, axes=1)[:, :steps]
            failed = failed + np.append(0.0, bent[0])
            fails = fails + [np.diff(bent[1], prepend=0.0), np.zeros(steps)]
        if self.switch is not None:
            at, other = self.switch
            later = _switched_starts(spread, self, at)
            add(later, other.D - self.D, other.fails - self.fails)
        for one in down.begun:
            fixed = one.time.fixed
            if fixed is not None and fixed - one.since >= self.interval:
                continue
            chance, own, its_failed, its_fails = self.own(one)
            failed = failed + chance * its_failed
            fails = fails + chance * its_fails
            starts[own] = starts.get(own, 0.0) + chance
        fails[0] = np.maximum(fails[0], 0.0)
        return _Passed(failed, fails, starts, rate, put_in)

    def put_in(
        self, down: _Down, passed: _Passed
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The units put into service in an interval: as masses on the grid's
        points, but for those put in at exact times, as what ``down`` had
        begun ends, whose chances and times after the interval's start are
        given, a row each."""
        spread, exact = passed.put_in, np.zeros(self.steps + 1)
        known: List[Tuple[float, float]] = []
        for one in down.begun:
            total = one.chance if one.since == 0.0 else one.left()
            still, held = self.going_on(one)
            masses = _masses(total, still, held, self.steps, self.h)
            if one.time.fixed is None:
                spread = spread + masses
            elif one.time.fixed - one.since < self.interval:
                exact = exact + masses
                known.append((one.chance, one.time.fixed - one.since))
        masses = spread + self.renewed(spread + exact)
        return masses, np.array(known).reshape(-1, 2).T

    def renewed(self, w: np.ndarray) -> np.ndarray:
        """The units put into service in the interval after the repairs of
        those put in as ``w``, masses on the grid's points, and of those that
        take their place, as such masses too."""
        from scipy.signal import fftconvolve

        return _halves(fftconvolve(w[:-1], self.renewals)[: self.steps])


def _halves(cells: np.ndarray) -> np.ndarray:
    """Masses in each cell of a grid, half of each put on each of its ends."""
    out = np.zeros(len(cells) + 1)
    out[:-1] += 0.5 * cells
    out[1:] += 0.5 * cells
    return out


def _rate(fails: np.ndarray, cell: int, h: float) -> np.ndarray:
    """The rate of the failures ``fails`` in each cell of a step ``h`` (see
    ``_failing``), and its slope, at the start of the first ``cell`` (0) or
    the end of the last (-1)."""
    rise, lean = fails[:, cell]
    end = lean if cell else -lean
    return np.array([rise + end, 2.0 * lean / h]) / h


def _later(values: np.ndarray, g: _Grid) -> np.ndarray:
    """``values`` on ``g.rho`` (or its cells) from an interval's start, on
    those from its end (none past the last of them)."""
    steps = g.steps
    return np.concatenate([values[steps:], np.zeros(steps)])


class BlockAvailability(NamedTuple):
    """The point availability of a unit new at 0 under block replacement,
    interval by interval (see ``block_availability``).

    At the start of the ``k``-th interval the unit is replaced with
    probability ``replaced[k]``, that it is up just before it (none at 0,
    where it starts new); each replacement is still going on a time ``u``
    after it began with probability ``replace.sf(u)``. A time ``s`` after the
    interval's start, the unit is in a repair after a failure with
    probability ``failed[k]``, and ``failures[k]`` is its expected number of
    failures in the interval by then: on ``grid``, and between its points
    linear but for ``weights[k]`` of ``bends``. If ``settled``, every later
    interval repeats the last one. The failures are those of the units that
    work as they are put in, and ``odds`` how many are dead on arrival for
    each: that ``(time, odds)`` for those put in from each time after an
    interval's start."""

    interval: float
    grid: np.ndarray
    failed: np.ndarray
    replaced: np.ndarray
    replace: _Duration
    settled: bool
    failures: np.ndarray
    bends: Bends
    weights: np.ndarray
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
    odds: Tuple[Tuple[float, float], ...] = ((0.0, 0.0),)


class _Interval(NamedTuple):
    """One interval of a unit followed from one block time to the next, on
    the grid ``g``: its row of a ``BlockAvailability``, with the units put
    into service at exact times in it and the rate of the failures it has no
    more of, which weight its ``Bends`` (see ``_Passed``). Through a cycle,
    its values are given that the cycle goes on (``replaced``, the probability
    that the block time at its start ends it, that it goes on to there), as
    it does past its start with probability ``going``."""

    g: _Grid
    failed: np.ndarray
    replaced: float
    failures: np.ndarray
    starts: Dict[Union[Own, Lasting], float]
    rate: np.ndarray
    inspected: Optional[float] = None
    going: float = 1.0

    @classmethod
    def of(cls, g: _Grid, passed: _Passed, replaced: float, **others):
        """The interval of a unit that ``passed`` it so."""
        failures = np.append(0.0, np.cumsum(passed.fails[0]))
        return cls(
            g,
            passed.failed,
            replaced,
            failures,
            passed.starts,
            passed.rate,
            **others,
        )


def _availability(
    intervals: List[_Interval], settled: bool, begun: Tuple[Begun, ...]
) -> BlockAvailability:
    """``intervals``, on one grid, as a ``BlockAvailability``."""
    g = intervals[0].g
    inspected = None
    if intervals[0].inspected is not None:
        inspected = np.array([each.inspected for each in intervals])
    # The units put into service at exact times: of each interval its own.
    own = list(dict.fromkeys(one for each in intervals for one in each.starts))
    weights = np.array(
        [
            [*(each.starts.get(one, 0.0) for one in own), *each.rate]
            for each in intervals
        ]
    )
    return BlockAvailability(
        g.interval,
        g.grid,
        np.array([each.failed for each in intervals]),
        np.array([each.replaced for each in intervals]),
        g.replace,
        settled,
        np.array([each.failures for each in intervals]),
        Bends(tuple(own), g.left),
        weights,
        begun,
        inspected,
        g.odds,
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
    up just before and just after a block time. ``g`` is what it was followed
    on."""

    up: float
    length: float
    failures: float
    replaced: float
    settled: BlockAvailability
    down_before: float
    g: _Grid

    @property
    def phase(self) -> np.ndarray:
        return self.settled.grid

    @property
    def availability(self) -> np.ndarray:
        settled, T = self.settled, self.settled.interval
        replacing = sum(
            settled.replace.in_progress(self.phase + back * T)
            for back in range(settled.replace.past(T) + 1)
        )
        down = BlockCurve(settled).failed_cells()
        down = down + settled.replaced[0] * replacing
        return np.clip(1.0 - down / np.diff(self.phase), 0.0, 1.0)

    @property
    def failure_rate(self) -> np.ndarray:
        # (What falls on the next block time is the next interval's.)
        ends = np.minimum(self.phase, self.settled.interval)
        failures = BlockCurve(self.settled).events(ends)["failures"]
        failures = np.diff(failures) + self._soon_back()
        return np.maximum(failures / np.diff(self.phase), 0.0)

    def _soon_back(self) -> np.ndarray:
        """What the failures in each cell gain once the units in a repair as
        the interval starts are followed by themselves. With the others, they
        are taken to be back evenly across each cell, as those of a quick
        repair are not, and until a replacement is over no others fail."""
        g = self.g
        fails, down = _failing(self.settled.failures[0]), _Down.none(g)
        for _ in range(g.fix.past(g.interval) + 1):
            down = down.later(g, fails)
        chance = float(down.wait[0])
        if chance <= 0.0:
            return np.zeros(g.steps)
        rest = down.wait - g.ending(down.rate)[0]

        def lasts(s: np.ndarray) -> np.ndarray:
            first, second, _ = g.left(s)
            going = np.interp(s, g.rho, rest, right=0.0)
            return (down.rate @ [first, -second] + going) / chance

        splits = g.left.splits
        first = First(down_sf=lasts, down_splits=splits[1:], maintenance=True)
        own = Own(0.0, g._unit(g.interval, first=first))
        gained = (
            chance * np.diff(own.failures(g.grid)) - g.follow(down).fails[0]
        )
        # (Dead ones among them are found as they are put in.)
        ((_, odds),) = g.odds
        return (1.0 + odds) * gained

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
    down = min(1.0, float(row.failed[0] + row.replaced * going_on))
    if row.inspected is not None:
        row = row._replace(inspected=1.0 - down)
    begun = tuple(
        one
        for back in range(1, past + 2)
        if not (one := Begun(row.replaced, back * T, g.replace, True)).over()
    )
    failures = float(row.failures[-1]) * length / T
    # One that works is put in for each, and for each replacement.
    ((_, odds),) = g.odds
    dead = odds * (failures + replaced)
    return BlockCycle(
        length - failures * g.fix.mean() - replaced * g.replace.mean(),
        length,
        failures + dead,
        replaced,
        _availability([row], True, begun),
        down,
        g,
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
    starts: Dict[Union[Own, Lasting], float] = {}
    rate = np.zeros(2)
    last = None
    for count, (each, carried) in enumerate(following):
        rest = last is not None and repeats(carried, last)
        if count == _MAX_INTERVALS or (rest and each.replaced <= 0.0):
            raise NotImplementedError(
                f"{why} that a cycle could not be followed to its end. "
                f"{_UNSUPPORTED}"
            )
        going = each.going / each.replaced if rest else each.going
        adds = going * np.concatenate([[1.0], each.failed, each.failures])
        total = total + adds
        for own, chance in each.starts.items():
            starts[own] = starts.get(own, 0.0) + going * chance
        rate = rate + going * each.rate
        if rest or np.all(adds <= _TAIL * total):
            break
        last = carried
    intervals = float(total[0])
    failed, failures = np.split(total[1:] / intervals, 2)
    row = each._replace(
        failed=failed,
        failures=failures,
        replaced=1.0 / intervals,
        starts={own: chance / intervals for own, chance in starts.items()},
        rate=rate / intervals,
    )
    return _long_run(row, intervals * each.g.interval)


def _until(
    following, repeats: Callable, horizon: float, g: _Grid, why: str
) -> Tuple[List[_Interval], bool]:
    """A unit's intervals on the grid ``g``, up to the one that the curve
    reads ``horizon`` in (``block_place``), which ``following`` yields with
    what was carried into each (see ``_followed``); or until they repeat, and
    whether they do: once one starts as the last did (``repeats``, of what is
    carried into each), which is all that the rest depends on (``horizon``
    ``inf``: until they do)."""
    most = max(3, _MAX_VALUES // (g.steps + 1))
    ends = float(block_place(np.array(horizon), g.interval))
    intervals: List[_Interval] = []
    last = None
    for each, carried in following:
        if len(intervals) >= 2 and repeats(carried, last):
            return intervals, True
        if len(intervals) == most:
            raise NotImplementedError(
                f"{why} has not settled after {most} intervals, as far as "
                f"the grid can follow it. {_UNSUPPORTED}"
            )
        intervals.append(each)
        last = carried
        if len(intervals) > ends:
            break
    return intervals, False


def _over_time(
    following, repeats: Callable, horizon: float, g: _Grid, head, why: str
) -> BlockAvailability:
    """A unit's values over ``[0, horizon]`` (from the end of its ``head``,
    if it has one), from its intervals on the grid ``g`` (see ``_until``)."""
    intervals, settled = _until(following, repeats, horizon, g, why)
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
    """How a unit reaches its first block time or inspection, ``length``
    after the start (see ``block_availability``): by its ``curve`` up to
    there. ``under_way`` is the repair or replacement it was in at the start
    (None if it was up), which may carry on past the block time.

    Replaced on condition, ``first`` is what an inspection judges the unit in
    service at the start by, or the one put into service since, as what it
    was in ended, at a time known (None if there is none by the inspection):
    the probability that it is still there, unfailed, at the inspection, and
    its age then; or, judged by its level, the level it had and how long that
    is before the inspection."""

    length: float
    curve: Any
    under_way: Optional[Begun] = None
    first: Optional[Tuple[float, float]] = None

    def failures(self, u: np.ndarray) -> np.ndarray:
        """Its expected failures before each ``u``."""
        return self.curve.events(u)["failures"]


def _begun_before(head) -> Tuple[Begun, ...]:
    """What a unit was in at its start, from the end of its ``head`` (None:
    from new)."""
    if head is None:
        return (_NEW,)
    if head.under_way is None:
        return ()
    return (head.under_way.later(head.length),)


def _late(head: BlockHead, h: float, most: int):
    """The points a step ``h`` apart back from the end of ``head`` to its
    start (``most`` steps, at most; the last back to the start itself, which
    may be nearer), from the first of them on."""
    cells = min(max(1, int(np.ceil(head.length / h - 1e-9))), most)
    return np.maximum(head.length - h * np.arange(cells, -1, -1), 0.0)


def _head_start(head: BlockHead, g: _Grid) -> _Down:
    """What a unit is in at its first block time, after ``head``: in the
    repairs of the failures before it, in cells of the grid's step back from
    it (as ``_Down.later`` takes an interval's), or in what it was in at the
    start."""
    # As far back as a repair can still be going on.
    back = _late(head, g.h, g.under_way.shape[1])
    failures = head.failures(back)
    # The first cell may be shorter, back to the start.
    width = back[1] - back[0]
    short = int(width < (1.0 - 1e-9) * g.h)
    wait, held, rate = g.under_repair(_failing(failures[short:]))
    if short and g.fix.fixed != 0.0:
        # Its failures at a constant rate.
        alone = max(failures[1] - failures[0], 0.0) / width
        (far, far_time, _), (near, near_time, _) = (
            g.left(g.rho + since) for since in head.length - back[:2]
        )
        under_way, its_time = near - far, near_time - far_time
        wait = wait + alone * under_way
        held = held - alone * np.diff(its_time)
        if len(back) == 2:
            rate = np.array([alone, 0.0])
    begun = tuple(one for one in _begun_before(head) if not one.over())
    return _Down(wait, np.zeros(g.length + 1), held, rate, begun)


def _put_in_since(head: BlockHead, g: _Grid, node) -> np.ndarray:
    """The units put into service from the start of ``head`` to its end that
    work as they are, by how long before the end, on the grid (``0, h, 2h,
    ...``): of those after each failure whose repair is over, and after what
    was going on at the start, if that takes a varying time (over at a time
    known, its unit is ``head.first``). Half of each cell's go to each of its
    ends."""
    if head.length > g.h * _MAX_GRID:
        raise NotImplementedError(
            f"Component {node!r}: it is inspected so soon after its first "
            "inspection, against the time to the first, that the ages of its "
            f"units there are too many to follow. {_UNSUPPORTED}"
        )
    # (Those put in at the start are in just after it.)
    back = np.maximum(_late(head, g.h, _MAX_GRID), np.nextafter(0.0, 1.0))
    before = np.nextafter(back, 0.0)
    # Those put in before each time: one for each failure by then, but what
    # is waited for.
    put_in = head.failures(back) - head.curve.down_at(before)
    put_in = (1.0 - g.dead) * put_in
    one = head.under_way
    if one is not None and one.time.fixed is not None:
        # Its unit is not among them: none are in until that is over, and
        # the count is then what the dead ones before that unit make it.
        put_in = np.maximum(put_in, g.dead)
    return _halves(np.maximum(np.diff(put_in), 0.0))[::-1]


def _unchanged(new: np.ndarray, old: np.ndarray) -> bool:
    """Whether what is carried into an interval is what was carried into the
    last: no value differs by more than ``_SETTLED`` of the largest."""
    return bool(np.max(np.abs(new - old)) <= _SETTLED * np.max(new))


def _hat_after(x: np.ndarray, at: Any, h: float) -> np.ndarray:
    """The share of each grid point's hat (the triangle of width ``2 h``
    over it, which a mass put on the point stands for) at or after ``at`` (a
    time, or one for each point)."""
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

    The units put into service are those of ``w`` (starts of the interval,
    masses on its points) and their renewals after a repair, by the old life.
    Of each point's mass, the share of its hat before ``at`` is the old
    life's; the next put-in of each of those, by ``u`` after ``at``, is
    ``sum_i old_i (H(u - x_i) - H(at - x_i))``, ``H`` the distribution of a
    life and its repair (of the units that have failed, all but those still in
    it). These and the share of ``w`` from ``at`` start the units of the new
    life, whose own renewals follow from them."""
    from scipy.signal import fftconvolve

    steps, x = g.steps, g.grid
    fails = np.clip(_values(g.life.ff, x), 0.0, 1.0)
    H = fails - g.repairing(_failing(fails))[: steps + 1]
    after = _hat_after(x, at, g.h)
    old = (w + g.renewed(w)) * (1.0 - after)
    reached = fftconvolve(old, H)[: steps + 1]
    by_then = float(old @ np.interp(at - x, x, H, left=0.0))
    carried = np.where(x >= at, np.maximum(reached - by_then, 0.0), 0.0)
    return w * after + _halves(np.diff(carried))


def _followed(grids, head: Optional[BlockHead] = None, cycle: bool = False):
    """A unit followed from one block time to the next (see
    ``block_availability``), each interval on its own grid of ``grids``
    (one grid again and again, on a period; one for each stretch between
    the times of a plan, ``plan_availability``): each as an ``_Interval``,
    with what was carried into it, on which all that follows depends: what the
    unit is in as the block time is taken (``_Down``), if it is not up. It is
    put into service once that is over.

    ``cycle``: through one cycle, from a replacement at 0 to the next
    (``_over_a_cycle``). A block time at which the unit is up ends it: what
    follows is given that it is down there."""
    going = 1.0
    down: Any = None
    previous: Any = None
    for g in grids:
        if previous is not None:
            down = down.onto(previous, g)
        elif head is not None:
            down = _head_start(head, g)
        else:
            down = _Down.none(g) if cycle else _Down.new(g)
        # Replaced if it is up at this block time.
        left = down.chance()
        replaced = begins = 1.0 - left
        if cycle and previous is not None:
            going *= left
            if going == 0.0:
                return
            down, begins = down.given(left), 0.0
        carried = down.at(g)
        down = down.replaced(begins, g.replace)
        passed = g.follow(down)
        yield _Interval.of(g, passed, replaced, going=going), carried
        down, previous = down.later(g, passed.fails), g


def block_cycle(
    life, repair, duration, interval: float, node=None
) -> BlockCycle:
    """The regeneration cycle of a component under block replacement, and
    its values over an interval in the long run.

    Parameters
    ----------
    life : surpyval model
        The time to failure: parametric, with a density, perhaps with units
        that never fail, or (where repairs take no time) that are dead on
        arrival.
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
    life, dead = live_units(life, repair, node, interval)
    g = _Grid(life, repair, duration, interval, node, dead)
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
    (``_Down.onto``). Every stretch but the first from new starts with the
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
    from ._curves import _new_unit_curve

    if lives is None:
        lives = [life] * len(lengths)
    if durations is None:
        durations = [duration] * len(lengths)
    units: dict = {}

    def grid(own, taken, length: float, **others) -> _Grid:
        # Units of one life share their curve, over the longest stretch.
        if id(own) not in units:
            alive, dead = live_units(own, repair, node, length)
            new = _new_unit_curve(alive, repair, max(lengths), node)
            units[id(own)] = alive, dead, new
        alive, dead, new = units[id(own)]
        return _Grid(
            alive, repair, taken, length, node, dead, new=new, **others
        )

    made: dict = {}
    grids = []
    for k, (length, own, taken) in enumerate(zip(lengths, lives, durations)):
        steps, key = None, (length, id(own), id(taken))
        if last_like is not None and k == len(lengths) - 1:
            wanted = _steps(own, last_like) * length / last_like
            steps = int(np.clip(np.ceil(wanted), _MIN_STEPS, _MAX_LAST_STEPS))
        if switch is not None and k == switch[0]:
            _, at, new_life = switch
            g = grid(own, taken, length, steps=steps)
            other = grid(new_life, taken, length, steps=g.steps)
            g.switch = float(at), other
        elif key in made:
            g = made[key]
        else:
            g = made[key] = grid(own, taken, length, steps=steps)
        grids.append(g)
    return _stretches(_followed(grids, head), head)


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
    life, dead = live_units(life, repair, node, interval)
    g = _Grid(life, repair, duration, interval, node, dead)
    return _over_time(
        _followed(repeat(g), head),
        _unchanged,
        horizon,
        g,
        head,
        f"Component {node!r}: under block replacement its availability from "
        "new",
    )
