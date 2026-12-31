"""What a unit's finest grid is off by in its first cells.

Soon after a unit is put in, or after it can first fail, the chance that it
has failed by the time ``x`` since goes as a power of that time, ``L x ** a``
(and ``p`` at once, if it may be dead on arrival), and the chance that a repair
is over by ``x`` as another, ``R x ** b``. A grid has each of them right over
every cell, and its mean. But that several, one after another, are over within
its first few cells it has only about right, whatever its step: and where
repairs often end almost at once (``b`` well under 1), that is a fair part of
all that happens.

What a unit of just those powers does is known. ``m`` lives and ``n`` repairs
one after another are over by ``x`` with the chance

    (L G(1 + a)) ** m (R G(1 + b)) ** n x ** c / G(1 + c),  c = m a + n b,

``G`` the gamma function: the Laplace transform of each is a power too, and
theirs the product. The failures by ``x`` are the sum of those over every
number of repairs, one more life each time (``p`` in place of ``L G(1 + a)``,
and no power, for one dead on arrival); less those of as many lives as repairs,
it is the chance of being down at ``x``. What a grid makes of the very same
unit is worked out as any unit's curve is. The one less the other is what the
grid is off by, for that unit and for the one it stands for: ``FirstCells``,
which its curve and its counts add (``GridCurve.put_right``)."""

from functools import cached_property
from typing import Callable, NamedTuple, Optional, Tuple

import numpy as np

#: How many cells are put right: past them a grid is right to about the
#: square of one over their number.
_CELLS = 64
#: The least chance, of all that has happened by the last of them, that a
#: number of lives and repairs is followed for; and the most of either.
_LEAST, _MOST = 1e-17, 256
#: The least chance that a time is over so soon that is told from the chance
#: that it is none, as a part of it.
_TOLD = 1e-13
#: How far from 1 the power of a time that starts at a rate may seem to be: the
#: rate at which one of any power within that starts to end is as good as the
#: same at every time that a computer tells from its start.
_AT_A_RATE = 1e-4
#: How often the chance of a time so soon over is halved, for the times that a
#: grid of it is worked out between: as often as it can be told from none.
_HALVINGS = 40.0


def _starts(size: float, power: float) -> float:
    """How fast ``size * y ** power`` changes just after 0: without end, for a
    power under 1."""
    if power > 1.0 or size == 0.0:
        return 0.0
    return size if power == 1.0 else size * np.inf


class _Time(NamedTuple):
    """A time over ``at_once`` with that chance, and with ``by_one * y **
    power`` more by ``y`` steps of a grid."""

    at_once: float
    by_one: float
    power: float

    @classmethod
    def of(cls, cdf: Callable, step: float) -> "_Time":
        """One that begins to end as that of the ``cdf`` does."""
        y = np.array([0.0, 0.25, 0.5, 1.0])
        at = np.asarray(cdf(step * y), dtype=float)
        quarter, half, one = at[1:] - at[0]
        if not (one > half > 0.0 and one > _TOLD * at[0]):
            return cls(float(at[0]), 0.0, 1.0)
        power = float(np.log2(one / half))
        # One that starts at a rate goes as the time itself, but for how it
        # bends within the step: half as much in half of it.
        if quarter > 0.0:
            sooner = float(np.log2(half / quarter))
            if abs(2.0 * sooner - power - 1.0) <= _AT_A_RATE:
                power = 1.0
        return cls(float(at[0]), float(one), power)

    def holds(self, cdf: Callable, step: float) -> float:
        """For how many steps it stands for the time of the ``cdf``, that it
        was taken from: until it has more than twice as many over, and would
        put in more than it puts right. (None, if so few of those are over ever
        sooner that no power falls so fast: a lognormal time's.)"""
        y = 2.0 ** np.arange(-10.0, np.log2(_CELLS) + 1.0)
        over = self.by(y) - self.at_once
        right = np.asarray(cdf(step * y), dtype=float) - self.at_once
        told = over > _TOLD * self.at_once
        not_so = np.flatnonzero(told & (over > 2.0 * right))
        return float(y[not_so[0]]) / 2.0 if len(not_so) else float(_CELLS)

    def by(self, y):
        """The chance that it is over by ``y`` steps."""
        with np.errstate(over="ignore"):
            return self.at_once + self.by_one * np.power(y, self.power)

    @property
    def starts(self) -> float:
        """How fast it is over, a step, just after 0."""
        at_a_rate = abs(self.power - 1.0) <= _AT_A_RATE
        return _starts(self.by_one, 1.0 if at_a_rate else self.power)

    def then(self, later: "_Time") -> "_Time":
        """The two, one after the other, as they begin to end: as the least
        power does of the ways that they may."""
        from scipy.special import gammaln

        a, b = self.power, later.power
        both = gammaln(1.0 + a) + gammaln(1.0 + b) - gammaln(1.0 + a + b)
        with np.errstate(over="ignore", invalid="ignore"):
            ways = [
                (a, self.by_one * later.at_once),
                (b, self.at_once * later.by_one),
                (a + b, self.by_one * later.by_one * np.exp(both)),
            ]
        some = [(power, size) for power, size in ways if size > 0.0]
        least = min([power for power, _ in some], default=1.0)
        soonest = sum(float(size) for power, size in some if power == least)
        return _Time(self.at_once * later.at_once, soonest, least)

    @property
    def transform(self) -> list:
        """Its parts' transforms: ``(coefficient, power)`` of each."""
        from scipy.special import gamma

        whole = self.by_one * gamma(1.0 + self.power)
        return [(self.at_once, 0.0), (whole, self.power)]


class _Powers(NamedTuple):
    """A sum of ``coefficients * y ** powers / G(1 + powers)``."""

    coefficients: np.ndarray
    powers: np.ndarray

    def times(self, parts: list) -> "_Powers":
        """That each followed by a time of the ``parts``' transforms has."""
        return _Powers(
            np.concatenate([self.coefficients * by for by, _ in parts]),
            np.concatenate([self.powers + power for _, power in parts]),
        )

    def __call__(self, y: np.ndarray, order: int) -> np.ndarray:
        """It at each ``y > 0``, integrated from 0 ``order`` times (or its
        rate of change, at -1)."""
        from scipy.special import gammaln

        powers = self.powers + order
        each = np.multiply.outer(np.log(y), powers) - gammaln(1.0 + powers)
        return np.exp(each) @ self.coefficients

    def at_first(self) -> float:
        """How fast it changes just after 0: as the least of its powers does,
        without end if that is under 1."""
        some = (self.coefficients != 0.0) & (self.powers != 0.0)
        least = float(np.min(self.powers[some], initial=np.inf))
        own = np.sum(self.coefficients[some & (self.powers == least)])
        return _starts(float(own), least)


class FirstCells:
    """What a grid of this ``step`` is off by in its first ``cells``, for a
    unit whose ``first`` life, those of the units put in after it (``later``)
    and whose ``repair`` begin to end as these times do; or, if it is followed
    ``alone``, for the first and its repair (see ``unit_curve``). Whether the
    grid follows the first ``by_itself``, it does so here too: it is not off
    by any of that. Or, for no ``cells``, how fast what it is off by changes
    just after its start, alone. It is read as what a curve follows by itself
    is (see ``GridCurve.followed``)."""

    def __init__(
        self,
        first: Optional[_Time],
        later: _Time,
        repair: _Time,
        step: float,
        alone: bool,
        by_itself: bool,
        cells: float = _CELLS,
    ):
        #: (None: as those put in after it are.)
        self.first, self.later, self.repair = first, later, repair
        self.step, self.alone, self.end = step, alone, cells * step
        self.by_itself = by_itself

    @cached_property
    def _known(self) -> Tuple[_Powers, _Powers]:
        """What it is right to have: the failures by each time, and the
        chance of being down."""
        later, repair = self.later, self.repair
        first = self.first or later
        put_in = np.ones((1, 1))
        if not self.alone:
            put_in = _put_in(later, repair)
        lives, repairs = np.indices(put_in.shape)
        (_, (life, a)), (_, (over, b)) = later.transform, repair.transform
        each = _Powers(
            (put_in * life**lives * over**repairs).ravel(),
            (a * lives + b * repairs).ravel(),
        )
        some = each.coefficients > 0.0
        failed = _Powers(*(part[some] for part in each)).times(first.transform)
        # (Exactly none, where a repair never takes any time.)
        lasts = [(1.0 - repair.at_once, 0.0), (-over, b)]
        return failed, failed.times(lasts)

    @cached_property
    def _grid(self):
        """The curve that a grid makes of it."""
        from ._point_availability import First, Survival, _grid_curve

        step = self.step

        def on_it(time: _Time) -> Tuple[Callable, np.ndarray, Callable]:
            """Its CDF, the times it is worked out between and its density."""
            by_one, power = time.by_one * time.power / step, time.power - 1.0
            halvings = np.arange(min(_HALVINGS / time.power, 1024.0))

            def density(x: np.ndarray) -> np.ndarray:
                # (Without end at 0, for a power of less than 1.)
                with np.errstate(divide="ignore"):
                    return by_one * (x / step) ** power

            return (
                lambda x: time.by(x / step),
                _CELLS * step * 0.5**halvings,
                density,
            )

        cdf, splits, pdf = on_it(self.later)
        ended, repair_splits, _ = on_it(self.repair)
        first = None
        if self.first is not None:
            own = on_it(self.first)
            first = First(own[0], own[1], pdf=own[2])
        return _grid_curve(
            cdf,
            splits,
            Survival(lambda x: 1.0 - ended(x), ended),
            repair_splits,
            step,
            _CELLS + 1,
            counts=True,
            first=first,
            up_pdf=pdf,
            alone=self.alone,
            # (One whose successors are asked for is followed so.)
            successors=self.by_itself,
        )

    def _more(
        self, x: np.ndarray, known: _Powers, order: int, on_grid: Callable
    ) -> np.ndarray:
        """By how much what is ``known`` is more than what is ``on_grid``."""
        y = x / self.step
        out, near = np.zeros(len(x)), (y > 0.0) & (x <= self.end)
        if near.any():
            right = known(y[near], order) * self.step**order
            out[near] = right - on_grid(x[near])
        return out

    def _within(self, x: np.ndarray, more: np.ndarray) -> np.ndarray:
        """``more``, but none from its end on."""
        return np.where(x < self.end, more, 0.0)

    def at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down at each ``x``."""
        more = self._more(
            x, self._known[1], 0, lambda x: self._grid.down_at(x)
        )
        return self._within(x, more)

    def integral(self, x: np.ndarray) -> np.ndarray:
        """That integrated from 0 to each ``x``."""
        x = np.minimum(x, self.end)
        return self._more(
            x, self._known[1], 1, lambda x: self._grid.downtime(x)
        )

    def rate(self, x: np.ndarray) -> np.ndarray:
        """Its rate of change at each ``x`` (at 0, just after it)."""

        def on_grid(x: np.ndarray) -> np.ndarray:
            return -self._grid.derivative(x, self.step)

        return self._rate(x, self._known[1], on_grid)

    def failed(self, x: np.ndarray) -> np.ndarray:
        """The expected failures before each ``x``."""

        def on_grid(x: np.ndarray) -> np.ndarray:
            return self._grid.events(x)["failures"]

        return self._within(x, self._more(x, self._known[0], 0, on_grid))

    def failing(self, x: np.ndarray) -> np.ndarray:
        """How fast those grow at each ``x`` (at 0, just after it)."""

        def on_grid(x: np.ndarray) -> np.ndarray:
            return self._grid.intensity(x)

        return self._rate(x, self._known[0], on_grid)

    def _rate(
        self, x: np.ndarray, known: _Powers, on_grid: Callable
    ) -> np.ndarray:
        """How fast what it is off by, of what is ``known`` and changes as
        ``on_grid`` on the grid, changes at each ``x``: at 0, just after it
        (none, if the grid has it change without end too)."""
        out = self._within(x, self._more(x, known, -1, on_grid))
        first = x == 0.0
        if first.any():
            with np.errstate(divide="ignore"):
                has = float(on_grid(np.zeros(1))[0])
            right = known.at_first() / self.step
            out[first] = right - has if np.isfinite(has) else 0.0
        return out

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which it bends as a grid does
        not."""
        here = self.end > 0.0 and start <= self.end <= stop
        return np.full(int(here), self.end)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times at which many units end together: none."""
        return np.empty(0)


def _put_in(life: _Time, repair: _Time) -> np.ndarray:
    """How often a unit has been put in after a number of lives and repairs
    that take some time (rows and columns), whatever ones that take none come
    between them, at the first: how many of each order there are, and the
    chances of those."""
    dead, at_once = life.at_once, repair.at_once
    # By the last cell, one life and its repair after another.
    again = life.by(float(_CELLS)) * repair.by(float(_CELLS))
    most = _MOST
    if again < 1.0:
        most = int(np.log(_LEAST) / np.log(max(again, _LEAST))) + 1
    size = min(most, _MOST) + 1
    rows = 1 if life.by_one == 0.0 else size
    out, whole = np.zeros((rows, size)), 1.0 - dead * at_once
    for m in range(rows):
        for n in range(size):
            before = 1.0 if m == n == 0 else 0.0
            before += dead * out[m, n - 1] if n else 0.0
            before += at_once * out[m - 1, n] if m else 0.0
            before += out[m - 1, n - 1] if m and n else 0.0
            out[m, n] = before / whole
    return out


def first_cells(
    first: Optional[Callable],
    up_cdf: Callable,
    repair_sf: Callable,
    step: float,
    alone: bool = False,
    by_itself: bool = False,
) -> Optional[FirstCells]:
    """What a grid of this ``step`` is off by in its first cells, for a unit
    whose life has the CDF ``up_cdf`` (its first unit's ``first``, if not
    new) and whose repair the survival function ``repair_sf``, followed
    ``alone`` or the first ``by_itself`` as the grid does. (None, where
    they do not go as powers of the time so far. Where none is back from a
    repair so soon a grid is right, but for the rate at the very start.)"""
    from ._point_availability import _ended

    laws = [_ended(repair_sf), up_cdf] + ([] if first is None else [first])
    repair, life, *own = times = [_Time.of(cdf, step) for cdf in laws]
    if max(time.by(_CELLS + 2.0) for time in times) > 1.0:
        return None
    cells = min(time.holds(cdf, step) for time, cdf in zip(times, laws))
    if cells < 1.0:
        return None
    if repair.at_once == repair.by_one == 0.0:
        cells = 0.0
    begun = own[0] if own else None
    return FirstCells(begun, life, repair, step, alone, by_itself, cells)
