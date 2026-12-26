"""Units that may be dead on arrival, followed by the live ones alone.

A unit put into service may be dead on arrival. It is then repaired, and as
new again it may be dead again: a live one is in after no repair, or one, or
several. Most of the units down in the hours after a planned replacement, or
in the first repairs of a fixed time, can be these, and a grid that spreads
what starts at a time over a step either side does not follow them.

So that time (``UntilLive``) is worked out by itself, and a unit's curve
(``_point_availability.unit_curve``) is that of one never dead on arrival,
which after each of its repairs and maintenance is down for as long again as
it takes until a live one is in: it is down at the same times. What that
does not count are the failures of those dead on arrival. A unit put in is
live with the same chance whatever came before it, so of all those put in by
a time, as many as the live ones times the odds are dead; and the live ones
are those that have failed, or come to their age, and the one that is up.
"""

from typing import Any, Callable, Optional, Tuple

import numpy as np

from ._model_utils import dead_apart

#: The steps the time until a live unit is in is followed in, to where one all
#: but surely is (or to the last time asked for).
_STEPS = 2**14


class UntilLive:
    """How long after a unit is put in, dead on arrival with the chance
    ``dead``, a live one is: no time, or its ``repair``, of that survival
    function (quantiles ``splits``), and as long again. ``sf`` is the
    chance that it is longer than each time, up to ``end`` and past it (to
    twice it, where it is over: at a jump, which is out of the way there),
    and ``splits`` are its quantiles where it is not none. (It is followed for
    as long as the end of a repair is spread over, at least: the cells it is
    summed on go by that, and the jump is not to be in the first of them.)

    ``fixed`` is the repair time, if it is always the same (see
    ``fixed_time``): the time is then a multiple of it. ``time`` is ``sf``
    and ``splits``, or None if it is never any time."""

    def __init__(
        self,
        dead: float,
        repair: Callable,
        splits,
        fixed: Optional[float],
        end: float,
    ):
        from ._point_availability import (
            _KNOT_PROBABILITIES,
            _NEVER,
            _inverted,
            repair_scale,
        )

        self.dead, self.fixed = dead, fixed
        #: How many are dead on arrival for each that is live.
        self.odds = dead / (1.0 - dead)
        splits = np.asarray(splits, dtype=float)
        splits = splits[np.isfinite(splits) & (splits > 0.0)]
        self.repair = repair, splits
        #: What a repair's end is spread over (or when most end at once).
        scale = repair_scale(repair, splits)
        self.width = scale.fixed or scale.width
        self.end = max(end, self.width)
        if fixed is None:
            self.sf = self._followed()
            left = 1.0 - _KNOT_PROBABILITIES
            times = _inverted(lambda y: self.sf(y) / dead, left)
            self.splits = np.union1d(splits, times[np.isfinite(times)])
        else:
            self.sf = self._repairs
            most = int(np.log(_NEVER) / np.log(dead)) + 1
            self.splits = fixed * np.arange(1.0, most + 1.0)
        self.time = None if self.fixed == 0.0 else (self.sf, self.splits)

    def _repairs(self, y: np.ndarray) -> np.ndarray:
        """``sf`` for a fixed repair time: one more unit has been put in at
        each multiple of it."""
        y = np.asarray(y, dtype=float)
        if not self.fixed:
            return np.zeros(np.shape(y))
        repairs = np.floor(y / self.fixed)
        repairs += (repairs + 1.0) * self.fixed <= y
        repairs -= repairs * self.fixed > y
        return self.dead ** (repairs + 1.0)

    def _followed(self) -> Callable:
        """The chance that a live unit is not in yet, of those put in from 0
        on: that of being down, of a unit that fails at 0 or never."""
        from ._point_availability import _NEVER, _moments, unit_curve

        # To about where it is all but sure: after as many repairs.
        sf, splits = self.repair
        top = float(splits.max(initial=0.0))
        mean, _ = _moments(sf, np.linspace(0.0, top, 4097), splits)
        reach = top + mean * np.log(_NEVER) / np.log(self.dead)
        while True:
            length = min(reach, 2.0 * self.end)
            curve = unit_curve(
                lambda x: np.full(np.shape(x), self.dead),
                (),
                *self.repair,
                length / _STEPS,
                _STEPS,
                as_given=True,
            )
            last = float(curve.down_at(np.array([length]))[0])
            if length >= 2.0 * self.end or last <= _NEVER:
                break
            reach *= 2.0

        def waiting(y: np.ndarray) -> np.ndarray:
            y = np.asarray(y, dtype=float)
            down = curve.down_at(np.minimum(y.ravel(), length))
            return np.where(y <= length, down.reshape(y.shape), 0.0)

        return waiting

    def repairs(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """How many units dead on arrival there may be until ``n`` live ones
        have been put in, and with what chances."""
        from scipy.stats import nbinom

        from ._point_availability import _NEVER

        if n == 0:
            return np.zeros(1), np.ones(1)
        most = int(nbinom.isf(_NEVER, n, 1.0 - self.dead)) + 1
        chances = nbinom.pmf(np.arange(most + 1), n, 1.0 - self.dead)
        number = np.flatnonzero(chances >= _NEVER)
        return number.astype(float), chances[number]


def fixed_time(sf: Callable, splits) -> Optional[float]:
    """The time of survival function ``sf`` (quantiles ``splits``), if it is
    always the same: 0, if it is none."""
    from ._point_availability import repair_scale

    if float(np.asarray(sf(np.zeros(1)))[0]) <= 0.0:
        return 0.0
    fixed = repair_scale(sf, splits).fixed
    if fixed is None:
        return None
    around = np.array([fixed * (1.0 - 1e-12), fixed])
    before, at = np.asarray(sf(around), dtype=float)
    return fixed if before >= 1.0 and at <= 0.0 else None


#: A life's CDF and quantiles, and a repair's survival function and its.
Unit = Tuple[Callable, Any, Callable, Any]


def live_alone(
    up_cdf: Callable,
    up_splits,
    repair_sf: Callable,
    repair_splits,
    up_pdf: Optional[Callable],
    stages: Optional[Callable],
    age: Optional[float],
    end: float,
    late: bool = False,
    known: Optional[UntilLive] = None,
) -> Optional[Tuple[Unit, dict]]:
    """The unit whose life has the CDF ``up_cdf`` (quantiles ``up_splits``)
    and whose repair the survival function ``repair_sf`` (``repair_splits``),
    as that of its live ones alone, for ``_point_availability._grid_curve``:
    those four, and what else is not as the unit has it. ``up_pdf``,
    ``stages`` and ``age`` are as ``unit_curve`` has them, and ``end`` the
    last time asked for. How long it is until a live one is in may be
    ``known`` already, if that goes as far. (None, if it is never dead on
    arrival, or always; or if those put in after 0 are at times that vary,
    which the grid follows, but for those that first fail as ``late``: see
    ``_point_availability._starts_late``.)"""
    dead = float(np.asarray(up_cdf(np.zeros(1)))[0])
    if not 0.0 < dead < 1.0:
        return None
    fixed = fixed_time(repair_sf, repair_splits)
    if age is None and not fixed and not late:
        return None
    until_live = known
    if until_live is None or until_live.end < end:
        until_live = UntilLive(dead, repair_sf, repair_splits, fixed, end)
    repair = repair_sf, repair_splits
    if until_live.time is not None:
        # A failure's repair, and until a live one is in.
        sf = until_live.sf
        repair = (lambda y: sf(y) / dead), until_live.splits

    def of_live(function: Callable) -> Callable:
        """``function`` of an age, none of which is of the dead ones, for
        one that is live."""
        return lambda x: function(x) / (1.0 - dead)

    others = dict(up_pdf=up_pdf, stages=stages)
    given = {
        name: None if function is None else of_live(function)
        for name, function in others.items()
    }
    unit = (live_cdf(up_cdf, dead), up_splits, *repair)
    return unit, dict(given, until_live=until_live)


def live_cdf(up_cdf: Callable, dead: float) -> Callable:
    """The CDF of the lives that do not end at once, of those of which a
    share ``dead`` do, whose CDF is ``up_cdf``: that of their own model, where
    there is one (beside those dead on arrival, the few that fail first would
    lose their digits)."""
    from ._point_availability import _OnGrids, on_grids

    if isinstance(up_cdf, _OnGrids):
        live, share = dead_apart(up_cdf.model)
        own = on_grids(up_cdf.of, live)
        if share and float(np.asarray(own(np.zeros(1)))[0]) == 0.0:
            return own
    return lambda x: (up_cdf(x) - dead) / (1.0 - dead)
