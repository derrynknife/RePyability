"""Exact long-run values of a component replaced on condition (#145).

Replaced on condition, a unit is inspected at every multiple of ``T`` while
it works, and replaced, as new, at an inspection at which it is more likely
than the threshold to fail before the next, given its age ``a``: ``1 - R(a
+ T) / R(a) > threshold``. Its failures are revealed and repaired as usual.
The inspections that replace it are regeneration points, so its long-run
values are its mean up time, failures and so on over a cycle, from one such
replacement to the next, over the cycle's mean length (renewal-reward); and
its availability over an inspection interval, which is what components
inspected at the same times share, is the cycle's over the mean number of
intervals in it.

A cycle is followed one inspection interval at a time, as under block
replacement (see ``_block_replacement``), by the steps that follow the unit
over time (``_followed``): the units put into service in an
interval are an alternating renewal process of lives and repairs from
their start, and the repairs still going on at its end carry into the
next. What differs is the inspection that ends the interval. Only a unit
old enough is replaced there; a younger one carries on into the next
interval as old as it is. So each interval also starts with the units
carried on, by their ages: one of age ``a`` is up a time ``t`` later with
probability ``R(a + t) / R(a)``, and its failure starts a repair, and a new
unit after it. A unit put into service at ``v`` in the interval is up at
its end, of age ``T - v``, with probability ``R(T - v)``, out of the units
put into service there: by the interval's input and after a repair since
(the renewal density of the units put into service).

Over time (#161), ``condition_availability`` follows the unit from new over
all the intervals, rather than one cycle's: each interval
starts with what the inspection at its start replaced, the repairs and
replacements carried into it and the units the inspection kept, by age.
In each, the unit is down at ``s`` if it is still to be put into service,
if a unit put into service in it is down (the renewal functions, as under
block replacement), or if a kept unit of age ``a`` has failed (with
probability ``(F(a + s) - F(a)) / R(a)``) and is still in its repair, so
the curve is a ``BlockCurve`` with the inspections counted too. After some
intervals it repeats from one to the next, which is its long-run cycle: it
does once an interval starts as the last did (``_Carried``), with the same
repairs and replacements carried into it and units of the same ages. That
its values are the last interval's is not enough: a unit may go through
many inspections before it can fail, or before the first that can replace
it. Nor is it enough that all but a few of the units are of the same ages:
those few may be all that are ever replaced (``_Carried.units``).

Started from a state, the unit reaches its first inspection by its own
curve. The unit in service at the start, and those put into service at a
time known (at an inspection, or a replacement of a fixed length after it),
are followed at the ages they have, so that an inspection decides on each at
its own; the others by their ages on the grid, where a mass stands for the
ages about its point: where the rule changes between two of them, an
inspection replaces the share of it past that age (``_Ages.replace``).
"""

import math
from itertools import repeat
from typing import Any, Dict, NamedTuple, Optional

import numpy as np

from ._block_replacement import (
    _MAX_LAST_STEPS,
    _MIN_STEPS,
    _TAIL,
    _UNSUPPORTED,
    BlockAvailability,
    BlockCycle,
    BlockHead,
    _check_life,
    _Down,
    _failing,
    _Grid,
    _hat_after,
    _head_start,
    _Interval,
    _long_run,
    _over_a_cycle,
    _over_time,
    _put_in_since,
    _steps,
    _stretches,
    _unchanged,
    _values,
)
from ._common import _cdf_from, _constant_rate, _old_enough
from ._model_utils import model_mean, never_fails

#: Grid steps, at least, up to the age from which an inspection replaces a
#: unit: those kept, put into service since the last, are of ages up to it.
_KEPT_STEPS = 64

#: The units in service of an age known: their chances, and those ages.
_NO_UNITS = np.empty((2, 0))

#: No unit gets to an age that it has no more than this chance of reaching
#: (see ``_Ages.last_replaced``), which is looked for at so many ages.
_NONE, _LOOKS = 1e-20, 2**16


class _Ages:
    """A life on a grid of ages ``0, h, 2h, ...``, extended as needed: its
    survival and CDF, and the share of the units about each age (spread over
    the age's hat, see ``_block_replacement._hat_after``) that an inspection
    replaces: those more likely than ``threshold`` to fail before the next,
    or, given ``older_than`` (at a shutdown, see ``_shutdowns``), those at
    least that old."""

    def __init__(
        self,
        life,
        h: float,
        interval: float,
        threshold: float,
        older_than: Optional[float] = None,
    ):
        self.life, self.h = life, h
        self.interval, self.threshold = interval, threshold
        self.older_than = older_than
        self.size = 0
        self.R = self.F = self.replace = np.empty(0)
        self._failing: Dict[float, np.ndarray] = {}
        self._last_replaced: Optional[float] = None
        #: The first age at which what an inspection does changes.
        self.change = math.inf
        #: The index of the age from which age no longer matters: units of
        #: any age from it on have the same future and are treated alike.
        #: It is 0 for a constant failure rate (but for ``older_than``),
        #: and where some units never fail, the age by which the others all
        #: have; for any other life, past the grid.
        self.alike = 0

    def likely(self, ages: np.ndarray) -> np.ndarray:
        """The chance that a unit of each age fails before the next
        inspection, ``1 - R(a + T) / R(a)``: from the cumulative hazard
        where the model gives one, which keeps a small one precise."""
        later = ages + self.interval
        Hf = getattr(self.life, "Hf", None)
        out = np.full(ages.shape, np.nan)
        if Hf is not None:
            gained = _values(Hf, later) - _values(Hf, ages)
            out = -np.expm1(-np.maximum(gained, 0.0))
        missing = np.isnan(out)
        if missing.any():
            now = np.clip(_values(self.life.sf, ages[missing]), 0.0, 1.0)
            then = np.clip(_values(self.life.sf, later[missing]), 0.0, 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                fails = np.where(now > 0.0, 1.0 - then / now, 1.0)
            out[missing] = fails
        return np.clip(np.nan_to_num(out, nan=1.0), 0.0, 1.0)

    def cover(self, last: int) -> None:
        """Extend the grid to cover the ages up to index ``last``."""
        if last < self.size:
            return
        size = max(last + 1, 2 * self.size, 1024)
        x = self.h * np.arange(size)
        self.R = np.clip(_values(self.life.sf, x), 0.0, 1.0)
        self.F = np.clip(_values(self.life.ff, x), 0.0, 1.0)
        self.replace = self._shares(x)
        self.size = size
        self.alike = size
        if self.older_than is None:
            never = never_fails(self.life)
            if _constant_rate(self.life) is not None:
                self.alike = 0
            elif never > 0.0:
                self.alike = int(np.sum(self.R - never > _TAIL))

    def replaces(self, ages: np.ndarray) -> np.ndarray:
        """Whether an inspection replaces a unit of each of ``ages``."""
        if self.older_than is not None:
            return _old_enough(ages, self.older_than)
        return self.likely(ages) > self.threshold

    def last_replaced(self) -> float:
        """An age past which no inspection replaces a unit that has any
        chance of getting there (``_NONE``); below 0 if none is ever
        replaced."""
        if self._last_replaced is None:
            gone = never_fails(self.life)
            gone = max(_NONE, gone + _TAIL * (gone > 0.0))
            end = self.interval
            while _values(self.life.sf, np.array([end]))[0] > gone:
                end *= 2.0
            x = np.geomspace(self.interval / _MIN_STEPS, end, _LOOKS)
            x = np.concatenate([[-1.0, 0.0], x])
            old = self.replaces(x[1:]) & (_values(self.life.sf, x[1:]) > gone)
            last = np.flatnonzero(old).max(initial=-2) + 2
            self._last_replaced = float(x[last])
        return self._last_replaced

    def _shares(self, x: np.ndarray) -> np.ndarray:
        """The share of the units about each age of ``x``, the grid, that an
        inspection replaces."""
        old = self.replaces(x)
        shares = old.astype(float)
        # Where the rule changes between two ages, the age at which it does.
        k = np.flatnonzero(old[1:] != old[:-1])
        low, high = x[k], x[k + 1]
        while True:
            middle = 0.5 * (low + high)
            if np.all((middle == low) | (middle == high)):
                break
            same = self.replaces(middle) == old[k]
            low = np.where(same, middle, low)
            high = np.where(same, high, middle)
        self.change = float(high[0]) if len(high) else math.inf
        change = np.where(old[k], -1.0, 1.0)
        np.add.at(shares, k, change * _hat_after(x[k], high, self.h))
        after = _hat_after(x[k + 1], high, self.h) - 1.0
        np.add.at(shares, k + 1, change * after)
        return shares

    def left(self, units: np.ndarray, by) -> np.ndarray:
        """Of the ``units`` of ages known, the chances that each is still in
        service a time ``by`` later, and its age then."""
        chances, ages = units
        now, then = _values(self.life.sf, np.array([ages, ages + by]))
        stay = chances * then > 0.0
        chances = chances[stay] * then[stay] / now[stay]
        return np.array([chances, (ages + by)[stay]])

    def failing(self, units: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """The failures of the ``units`` of ages known in each cell of
        ``grid``, the interval's (see ``_block_replacement._failing``). An
        age's are worked out once: ages recur from one inspection to the
        next."""
        out = np.zeros((2, len(grid) - 1))
        for chance, age in units.T:
            if age not in self._failing:
                counts = _cdf_from(self.life, age)(grid)
                self._failing[age] = _failing(counts)
            out += chance * self._failing[age]
        return out


def _longest_step(
    life, interval: float, threshold: float, older_than: Optional[float]
) -> float:
    """The longest step of a grid that follows the units an inspection
    keeps, by age, where the next is an ``interval`` later (``inf`` for
    none)."""
    if older_than is not None:
        return older_than / _KEPT_STEPS if older_than > 0.0 else math.inf
    if interval == math.inf:
        return math.inf  # none is kept
    ages = _Ages(life, interval / _MIN_STEPS, interval, threshold)
    ages.cover(_MIN_STEPS)
    return ages.change / _KEPT_STEPS


class _Carried(NamedTuple):
    """What is carried into an interval, as its starting inspection finds it,
    on which a unit's future depends: ``down``, the repairs and replacements
    still going on (their probabilities, see
    ``_block_replacement._followed``); and the units up, ``by_age`` on the
    grid from index ``lo``, and ``exact``, those of ages known."""

    down: np.ndarray
    lo: int
    by_age: np.ndarray
    exact: np.ndarray

    def size(self, h: float) -> int:
        """How many ages on the grid of step ``h`` its units take."""
        oldest = float(self.exact[1].max(initial=0.0))
        return max(self.lo + len(self.by_age), int(oldest / h) + 2)

    def units(self, ages: _Ages, size: int) -> np.ndarray:
        """The units up of each of ``size`` ages on the grid or younger, those
        of any age from ``ages.alike`` on counted at that age; and, a second
        row, all that were put into service with them, for each of an age at
        which one may yet be replaced: so few may get there that they are
        lost among the younger, but they are all that ever will be."""
        masses = np.zeros(size)
        masses[self.lo : self.lo + len(self.by_age)] = self.by_age  # noqa
        chances, exact = self.exact
        last = np.ceil(exact / ages.h - 1e-9).astype(int)
        np.add.at(masses, last, chances)
        if ages.alike < size:
            masses[ages.alike] = masses[ages.alike :].sum()  # noqa: E203
            masses[ages.alike + 1 :] = 0.0  # noqa: E203
        put_in = np.zeros(size)
        counted = ages.h * np.arange(size) <= ages.last_replaced()
        np.divide(masses, ages.R[:size], put_in, where=counted & (masses > 0))
        return np.cumsum([masses, put_in], axis=1)

    def repeats(self, last: "_Carried", ages: _Ages) -> bool:
        """Whether it is what the inspection before found, ``last``: the same
        repairs and replacements still going on, and the same units up, by
        age."""
        if not _unchanged(self.down, last.down):
            return False
        size = max(self.size(ages.h), last.size(ages.h))
        # Whatever ages they have reached: a unit may have gone through many
        # inspections, past the grid, with no chance of failing yet.
        ages.cover(size)
        new, old = self.units(ages, size), last.units(ages, size)
        return all(map(_unchanged, new, old))


def _kept_failing(ages: _Ages, lo: int, weight: np.ndarray, steps: int):
    """The failures of a unit kept at an inspection in each of the ``steps``
    cells after it (see ``_block_replacement._failing``): ``weight``, by age
    from index ``lo``, is the probability that it was kept at that age over
    that of reaching it."""
    from scipy.signal import fftconvolve

    ending = _failing(ages.F[lo : lo + len(weight) + steps])  # noqa: E203
    return fftconvolve(ending, weight[None, ::-1], mode="valid", axes=1)


def _merge(lo_a: int, a: np.ndarray, lo_b: int, b: np.ndarray):
    """Two arrays of masses on the age grid, from ages ``lo_a`` and
    ``lo_b``, added: from the smaller, as one array."""
    if not a.size:
        return lo_b, b
    if not b.size:
        return lo_a, a
    lo = min(lo_a, lo_b)
    hi = max(lo_a + len(a), lo_b + len(b))
    out = np.zeros(hi - lo)
    out[lo_a - lo : lo_a - lo + len(a)] += a  # noqa: E203
    out[lo_b - lo : lo_b - lo + len(b)] += b  # noqa: E203
    return lo, out


def _the_rest(total: float, up: float) -> float:
    """What the chances of the units put into service since the last
    inspection that are up at this one (by age or by level), ``total``
    together, are to be taken times: to add up to ``up``, what the units down
    then and those kept at the last inspection leave, so that no probability
    is lost from one inspection to the next."""
    return max(up, 0.0) / total if total > 0.0 else 1.0


def _head_ages(
    head: BlockHead, g: _Grid, ages: _Ages, up: float, node
) -> np.ndarray:
    """The units put into service since the start (but for ``head.first``)
    that are up at the first inspection, with probability ``up``, by age on
    the grid (``0, h, 2h, ...``): each, of age ``a``, if it has not failed
    since, ``R(a)``."""
    masses = _put_in_since(head, g, node)
    ages.cover(len(masses))
    masses = masses * ages.R[: len(masses)]
    return masses * _the_rest(float(masses.sum()), up)


def _regrid(lo: int, masses: np.ndarray, h: float, onto: float):
    """Masses on the age grid of step ``h`` (from age index ``lo``) put
    onto the grid of step ``onto``: each split between the two nearest
    ages of the new grid, so that the total and the mean age are kept."""
    if not masses.size or onto == h:
        return lo, masses
    x = (lo + np.arange(masses.size)) * (h / onto)
    below = np.floor(x).astype(np.int64)
    upper = x - below
    first = int(below[0])
    out = np.zeros(int(below[-1]) - first + 2)
    np.add.at(out, below - first, masses * (1.0 - upper))
    np.add.at(out, below - first + 1, masses * upper)
    return first, out


class _Stretch(NamedTuple):
    """An interval from one inspection to the next: its grid, and the
    ages (on that grid's step) its starting inspection judges with."""

    grid: _Grid
    ages: _Ages


def _inspect(ages: _Ages, lo_up: int, by_age: np.ndarray, exact: np.ndarray):
    """An inspection: of the units up at it, ``by_age`` on the grid (from
    ``lo_up``) and those of ages known (``exact``), the old enough are
    replaced. Returns the probability replaced, that inspected, and the units
    kept, by age and of ages known."""
    ages.cover(lo_up + len(by_age))
    old = ages.replace[lo_up : lo_up + len(by_age)]  # noqa: E203
    due = ages.replaces(exact[1])
    inspected = float(by_age.sum() + exact[0].sum())
    replaced = float(by_age @ old + exact[0][due].sum())
    kept = by_age * (1.0 - old)
    nonzero = np.flatnonzero(kept > 0.0)
    lo, aged = 0, np.empty(0)
    if nonzero.size:
        lo = lo_up + int(nonzero[0])
        aged = kept[nonzero[0] : nonzero[-1] + 1]  # noqa: E203
    return replaced, inspected, lo, aged, exact[:, ~due]


def _followed(
    stretches,
    life,
    node=None,
    head: Optional[BlockHead] = None,
    cycle: bool = False,
):
    """A unit replaced on condition followed from one inspection to the
    next (see ``condition_availability``), each interval on its own
    ``_Stretch``: the same again and again on a period, one for each
    stretch between given times. Yields each as an ``_Interval``, with the
    probability up at its starting inspection, and what was carried into it
    (``_Carried``): what the unit is in if it is down, as in
    ``_block_replacement._followed``, and the units up.
    ``cycle``, as there: through one cycle, from a replacement at 0 to the
    next."""
    going = 1.0
    down: Any = None
    previous: Any = None
    # The units up at an inspection: by age on the grid from ``lo_up``, and
    # those put into service at exact times, or in service at the start, by
    # their own ages.
    lo_up, by_age, exact = 0, np.empty(0), _NO_UNITS
    for stretch in stretches:
        g, ages = stretch.grid, stretch.ages
        steps = g.steps
        if previous is None and head is None:
            # The first interval: put into service new at 0, no inspection
            # (or replaced at one, at the start of a cycle).
            down = _Down.none(g) if cycle else _Down.new(g)
            replaced = inspected = float(cycle)
            carried = _Carried(down.at(g), lo_up, by_age, exact)
            lo, aged = 0, np.empty(0)
        else:
            if previous is None:
                assert head is not None
                down = _head_start(head, g)
                if head.first is not None:
                    exact = np.array(head.first)[:, None]
                up = 1.0 - down.chance() - float(exact[0].sum())
                by_age = _head_ages(head, g, ages, up, node)
            else:
                # The inspection that ends the last interval, judged on this
                # one's grid of ages.
                down = down.onto(previous, g)
                lo_up, by_age = _regrid(lo_up, by_age, previous.h, g.h)
            carried = _Carried(down.at(g), lo_up, by_age, exact)
            replaced, inspected, lo, aged, exact = _inspect(
                ages, lo_up, by_age, exact
            )
        begins = replaced
        if cycle and previous is not None:
            # The units down, and those kept, go on.
            begins = 0.0
            left = down.chance() + float(aged.sum() + exact[0].sum())
            going *= left
            if going == 0.0:
                return
            down, aged = down.given(left), aged / left
            exact = np.array([exact[0] / left, exact[1]])
        kept = ages.failing(exact, g.grid)
        survivors = np.empty(0)
        if aged.size:
            # The units the inspection kept, by age.
            n = len(aged)
            ages.cover(lo + n + steps)
            R_now = ages.R[lo : lo + n]  # noqa: E203
            weight = np.where(R_now > 0.0, aged / np.maximum(R_now, 1e-300), 0)
            kept += _kept_failing(ages, lo, weight, steps)
            survivors = weight * ages.R[lo + steps : lo + n + steps]  # noqa
        kept[0] = np.maximum(kept[0], 0.0)
        exact = ages.left(exact, g.interval)
        down = down.replaced(begins, g.replace)
        passed = g.follow(down, kept)
        yield (
            _Interval.of(
                g, passed, replaced, inspected=inspected, going=going
            ),
            carried,
        )
        # The units up at the inspection that ends the interval, by age:
        # those put into service in it, as old as the time since, and those
        # kept, an interval older.
        put_in, known = g.put_in(down, passed)
        fresh = (put_in * ages.R[steps::-1])[::-1]
        chances, after = known
        new = np.array([chances, np.zeros(len(chances))])
        new = ages.left(new, g.interval - after)
        down = down.later(g, passed.fails)
        up = 1.0 - down.chance() - float(survivors.sum() + exact[0].sum())
        share = _the_rest(float(fresh.sum() + new[0].sum()), up)
        new[0] *= share
        exact = np.concatenate([exact, new], axis=1)
        lo_up, by_age = _merge(0, share * fresh, lo + steps, survivors)
        previous = g


def _on_period(life, repair, duration, interval, threshold, node, older_than):
    """The ``_Stretch`` of a unit inspected every ``interval``."""
    longest = _longest_step(life, interval, threshold, older_than)
    g = _Grid(life, repair, duration, interval, node, longest=longest)
    ages = _Ages(life, g.h, g.interval, threshold, older_than)
    ages.cover(g.steps)
    return _Stretch(g, ages)


def condition_cycle(
    life,
    repair,
    duration,
    interval: float,
    threshold: float,
    node=None,
    older_than: Optional[float] = None,
) -> BlockCycle:
    """The regeneration cycle of a component replaced on condition, and its
    values over an inspection interval in the long run.

    Parameters
    ----------
    life, repair, duration, interval, node
        As for ``block_replacement.block_cycle``: the inspections are every
        ``interval``, and ``duration`` is the time a replacement takes.
    threshold : float
        The chance of failing before the next inspection above which an
        inspection replaces the unit.
    older_than : float, optional
        In place of the threshold, the age at or past which an inspection
        replaces the unit (at a shutdown).

    Returns
    -------
    BlockCycle
        For a unit that no inspection would replace, of a life and a repair.

    Raises
    ------
    NotImplementedError
        As ``block_cycle`` does, or if the unit is replaced so rarely, for
        its failures and repairs, that a cycle could not be followed to its
        end.
    """
    stretch = _on_period(
        life, repair, duration, interval, threshold, node, older_than
    )
    g, ages = stretch.grid, stretch.ages
    if ages.last_replaced() >= 0.0:
        return _over_a_cycle(
            _followed(repeat(stretch), life, node, cycle=True),
            lambda now, last: now.repeats(last, ages),
            f"Component {node!r}: replaced on condition, it is so rarely "
            "replaced, for its failures and repairs (never, if some of its "
            "units neither fail nor are replaced),",
        )
    # Then a plain alternating renewal process of lives and repairs.
    length = float(model_mean(life)) + g.fix.mean()
    if not (0.0 < length < math.inf):
        raise NotImplementedError(
            f"Component {node!r} is never replaced on condition, and its "
            f"life has no finite mean. {_UNSUPPORTED}"
        )
    down = np.full(g.steps + 1, g.fix.mean() / length)
    row = _Interval(g, down, 0.0, g.grid / length, {}, np.zeros(2), 1.0)
    return _long_run(row, length, 0.0)


def condition_availability(
    life,
    repair,
    duration,
    interval: float,
    threshold: float,
    horizon: float,
    node=None,
    head: Optional[BlockHead] = None,
    older_than: Optional[float] = None,
) -> BlockAvailability:
    """The point availability of a component replaced on condition, new at
    0 (or after ``head``), over ``[0, horizon]`` or until it repeats from
    one inspection interval to the next (see the module docstring).

    Parameters
    ----------
    life, repair, duration, interval, threshold, node
        As for ``condition_cycle``.
    horizon : float
        The last time the availability is needed at (from the first
        inspection, after a ``head``); ``inf`` to follow it until it
        settles (into its long-run cycle).
    head : BlockHead, optional
        How the unit reaches its first inspection, started from a state;
        by default None: new at 0.
    older_than : float, optional
        As for ``condition_cycle``.

    Returns
    -------
    BlockAvailability
        With ``inspected``, the probability that the unit is up at each
        interval's starting inspection; ``replaced``, that the inspection
        replaces it.

    Raises
    ------
    NotImplementedError
        As ``condition_cycle`` does, or if the availability has not settled
        into repeating within the intervals the grid can keep.
    """
    stretch = _on_period(
        life, repair, duration, interval, threshold, node, older_than
    )
    return _over_time(
        _followed(repeat(stretch), life, node, head),
        lambda now, last: now.repeats(last, stretch.ages),
        horizon,
        stretch.grid,
        head,
        f"Component {node!r}: replaced on condition, its availability",
    )


def condition_plan_availability(
    life,
    repair,
    duration,
    lengths,
    threshold: float,
    node=None,
    head: Optional[BlockHead] = None,
    older_than: Optional[float] = None,
    last_like: Optional[float] = None,
) -> list:
    """The point availability of a component inspected at the times of a
    plan (a shutdown's given times) and replaced there on condition,
    stretch by stretch: a ``BlockAvailability`` of one interval for each
    of ``lengths``, the times from one inspection (or 0, or the end of a
    ``head``) to the next.

    The unit is followed as ``condition_availability`` follows it, each
    stretch on a grid of its own length (stretches of one length share
    theirs, so that equal stretches are inspection on that period). What
    is carried from one stretch into the next is put onto the next one's
    grid: the repairs and replacements still going on (``_Down.onto``), and
    the units the inspection kept, by age, each age's mass split between the
    two nearest ages of the new grid (``_regrid``). An inspection judges a
    unit by the time to the next one (the stretch it starts), or, at the
    last, by none to come: a unit is then more likely than any threshold
    below 1 to fail before it, as the simulation has it.

    Parameters
    ----------
    life, repair, duration, threshold, node, head, older_than
        As for ``condition_availability``.
    lengths : sequence of float
        Each stretch's length, positive.
    last_like : float, optional
        For a last stretch that ends at no time of the plan: the length of
        a stretch whose grid's step it takes (see
        ``_block_replacement.plan_availability``); its inspection at the
        start is the plan's last.

    Returns
    -------
    list of BlockAvailability
    """
    from ._curves import _new_unit_curve

    _check_life(life, node, max(lengths))
    # A new unit's curve, over the longest stretch.
    new = _new_unit_curve(life, repair, max(lengths), node)
    # The time each stretch's starting inspection looks ahead to: none at the
    # plan's last.
    aheads = [float(length) for length in lengths]
    if last_like is not None:
        aheads[-1] = math.inf
    finest = {
        ahead: _longest_step(life, ahead, threshold, older_than)
        for ahead in set(aheads)
    }
    made: dict = {}
    stretches = []
    for k, (length, ahead) in enumerate(zip(lengths, aheads)):
        # Fine enough for the units kept at its start, and at its end.
        longest = min(finest[at] for at in aheads[k : k + 2])  # noqa: E203
        steps = None
        if ahead == math.inf:
            assert last_like is not None
            wanted = _steps(life, last_like, None, longest)
            wanted = np.ceil(wanted * length / last_like)
            steps = int(np.clip(wanted, _MIN_STEPS, _MAX_LAST_STEPS))
        key = (float(length), steps, ahead, longest)
        if key not in made:
            g = _Grid(
                life,
                repair,
                duration,
                length,
                node,
                steps=steps,
                new=new,
                longest=longest,
            )
            ages = _Ages(life, g.h, ahead, threshold, older_than)
            ages.cover(g.steps)
            made[key] = _Stretch(g, ages)
        stretches.append(made[key])
    return _stretches(_followed(stretches, life, node, head), head)
