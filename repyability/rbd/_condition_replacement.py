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
replacement (see ``_block_replacement``): the units put into service in an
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

Over time (#161), ``condition_availability`` follows the same recursion
from new over all the intervals, rather than one cycle's: each interval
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
many inspections before the first that can replace it. Started from a
state, the unit reaches its first inspection by its own curve; the unit in
service at the start is followed at its exact age, so that the inspections
decide on it at the age it has, and the units put into service since by
their ages on the grid.
"""

import math
from typing import Callable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.utils.vectors import dot

from ._block_replacement import (
    _MAX_INTERVALS,
    _MAX_VALUES,
    _SETTLED,
    _TAIL,
    _UNSUPPORTED,
    Begun,
    BlockAvailability,
    _availability,
    _begun_before,
    _carry,
    _cumulative,
    _failing,
    _grid,
    _head_start,
    _Interval,
    _later,
    _masses,
    _onto,
    _replacing,
    _running,
    _stretches,
    _unchanged,
    _values,
)
from ._common import _cdf_from, _constant_rate
from ._model_utils import model_mean, never_fails


class ConditionCycle(NamedTuple):
    """A regeneration cycle under replacement on condition: the fields of a
    ``BlockCycle`` (over an inspection interval, ``before`` and ``after``
    an inspection), and ``replaced``, the mean number of replacements in a
    cycle: 1, or 0 for a unit that no inspection would replace, whose cycle
    is then a life and a repair."""

    up: float
    length: float
    failures: float
    phase: np.ndarray
    availability: np.ndarray
    failure_rate: np.ndarray
    before: float
    after: float
    planned: np.ndarray
    replaced: float


class _Ages:
    """A life on a grid of ages ``0, h, 2h, ...``, extended as needed: its
    survival and CDF, its integrated survival, and whether an inspection
    replaces a unit of each age: one more likely than ``threshold`` to
    fail before the next, or, given ``older_than`` (at a shutdown, see
    ``_shutdowns``), one at least that old. Either rule replaces every
    unit older than the youngest it replaces."""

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
        self.R = self.F = self.up = np.empty(0)
        self.replace = np.empty(0, dtype=bool)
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
        self.up = _cumulative(
            lambda v: np.clip(_values(self.life.sf, v), 0.0, 1.0), x
        )
        self.replace = self.replaces(x)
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
            # A grid age within rounding of the rule's is at it.
            return ages >= self.older_than * (1.0 - 1e-12)
        return self.likely(ages) > self.threshold


def _never_replaced(ages: _Ages, steps: int) -> bool:
    """Whether no inspection would ever replace a unit: none at an age the
    unit has more than a negligible chance of reaching."""
    last = steps
    while True:
        ages.cover(last)
        reach = ages.R[: last + 1] > 1e-14
        if ages.replace[: last + 1][reach].any():
            return False
        if not reach[-1]:
            return True
        if last > 64 * _MAX_INTERVALS:
            return False
        last *= 2


class _Carried(NamedTuple):
    """What a unit's future depends on just after an inspection: ``down``,
    the repairs and replacements still going on (their probabilities, see
    ``_block_replacement._followed``); the units kept, ``aged`` by age on
    the grid from index ``lo``; and the unit in service at the start, if
    kept, ``first``: its probability and exact age."""

    down: np.ndarray
    lo: int
    aged: np.ndarray
    first: Optional[Tuple[float, float]] = None

    def by_age(self, ages: _Ages, size: int) -> np.ndarray:
        """The units kept of each of ``size`` ages on the grid or younger,
        those of any age from ``ages.alike`` on counted at that age."""
        masses = np.zeros(size)
        masses[self.lo : self.lo + len(self.aged)] = self.aged  # noqa: E203
        if self.first is not None:
            chance, age = self.first
            masses[int(np.ceil(age / ages.h - 1e-9))] += chance
        if ages.alike < size:
            masses[ages.alike] = masses[ages.alike :].sum()  # noqa: E203
            masses[ages.alike + 1 :] = 0.0  # noqa: E203
        return np.cumsum(masses)

    def repeats(self, last: "_Carried", ages: _Ages) -> bool:
        """Whether it is what was carried past the inspection before,
        ``last``: the same repairs and replacements still going on, and the
        same units kept, by age."""
        if not _unchanged(self.down, last.down):
            return False
        size = max(self.lo + len(self.aged), last.lo + len(last.aged)) + 1
        for carried in (self, last):
            if carried.first is not None:
                size = max(size, int(carried.first[1] / ages.h) + 2)
        change = self.by_age(ages, size) - last.by_age(ages, size)
        return bool(np.max(np.abs(change)) <= _SETTLED)


def _kept_failing(ages: _Ages, lo: int, weight: np.ndarray, steps: int):
    """The probability that a unit kept at an inspection fails in each of
    the ``steps`` cells after it: ``weight``, by age from index ``lo``, the
    probability that it was kept at that age over that of reaching it."""
    from scipy.signal import fftconvolve

    ending = np.diff(ages.F[lo : lo + len(weight) + steps])  # noqa: E203
    return np.maximum(fftconvolve(ending, weight[::-1], mode="valid"), 0.0)


def _mended(cells: np.ndarray, g) -> Tuple[np.ndarray, np.ndarray]:
    """The units kept at an inspection that fail after it, with probability
    ``cells`` in each cell of the interval: by each of ``g.rho`` from it,
    still in the repair, and back in service as new. Each repair is
    integrated exactly over its cell."""
    from scipy.signal import fftconvolve

    mending, back = np.zeros((2, g.length + 1))
    if cells.any():
        rate, length = cells / g.h, g.length
        mending[1:] = fftconvolve(rate, g.in_repair[:length])[:length]
        back[1:] = fftconvolve(rate, np.diff(g.done)[:length])[:length]
    return np.maximum(mending, 0.0), np.maximum(back, 0.0)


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


def _the_rest(masses: np.ndarray, up: float) -> np.ndarray:
    """``masses``, the units put into service since the last inspection
    that are up at this one (by age or by level), scaled to the probability
    ``up`` of such a unit: what the units down then and those kept at the
    last inspection leave, so that no probability is lost from one
    inspection to the next."""
    total = float(masses.sum())
    return masses * (max(up, 0.0) / total) if total > 0.0 else masses


def condition_cycle(
    life,
    repair,
    duration,
    interval: float,
    threshold: float,
    node=None,
    older_than: Optional[float] = None,
) -> ConditionCycle:
    """The regeneration cycle of a component replaced on condition.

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
    ConditionCycle

    Raises
    ------
    NotImplementedError
        As ``block_cycle`` does, or if the unit is replaced so rarely, for
        its failures and repairs, that a cycle could not be followed to its
        end.
    """
    from scipy.signal import fftconvolve

    g = _grid(life, repair, duration, interval, node, starts=True)
    assert g.renewals is not None and g.done is not None  # starts=True
    steps, h, T = g.steps, g.h, g.interval
    ages = _Ages(life, h, T, threshold, older_than)
    if _never_replaced(ages, steps):
        # Then a plain alternating renewal process of lives and repairs.
        mttf = float(model_mean(life))
        mttr = (
            float(g.fix.fixed)
            if g.fix.fixed is not None
            else float(model_mean(repair))
        )
        length = mttf + mttr
        if not (0.0 < length < math.inf):
            raise NotImplementedError(
                f"Component {node!r} is never replaced on condition, and its "
                f"life has no finite mean. {_UNSUPPORTED}"
            )
        available = mttf / length
        return ConditionCycle(
            mttf,
            length,
            1.0,
            g.grid,
            np.full(steps, available),
            np.full(steps, 1.0 / length),
            available,
            available,
            np.zeros(steps),
            0.0,
        )

    # The units put into service: the one put in, and one after each repair
    # (half of each cell's renewals at each of its ends).
    renewals = np.diff(g.renewals)
    put_in = np.zeros(steps + 1)
    put_in[0] = 1.0
    put_in[:-1] += 0.5 * renewals
    put_in[1:] += 0.5 * renewals
    A_middle = 0.5 * (g.A[1:] + g.A[:-1])
    # What is carried into each interval, with probability ``due``: first
    # the replacement that starts the cycle.
    wait, held = g.replace.lasts(g.rho), g.replace.in_progress(g.rho)
    due = 1.0
    lo, aged = 0, np.empty(0)
    up = cycle = failures = replaced = 0.0
    up_at = np.zeros(steps)
    failing = np.zeros(steps)
    up_at_end = 0.0
    ages.cover(steps)
    # The probability that the cycle is still going, and what the units carry
    # past an inspection, given that it is. Once that is what it was at the
    # last, each interval's share of the cycle falls by the same ratio from
    # the one before, and the rest is a geometric series.
    going = 1.0
    last: Optional[_Carried] = None
    for block in range(_MAX_INTERVALS):
        before_sums = (up, failures, up_at.copy(), failing.copy(), up_at_end)
        if aged.size:
            # The units carried on from earlier inspections, by age.
            n = len(aged)
            ages.cover(lo + n + steps)
            R_now = ages.R[lo : lo + n]  # noqa: E203
            weight = np.where(R_now > 0.0, aged / np.maximum(R_now, 1e-300), 0)
            fail_cells = _kept_failing(ages, lo, weight, steps)
            # Up at each end of a cell: those carried on, less those failed.
            up_ends = float(aged.sum()) - np.concatenate(
                [[0.0], np.cumsum(fail_cells)]
            )
            up += dot(
                weight,
                ages.up[lo + steps : lo + n + steps]  # noqa: E203
                - ages.up[lo : lo + n],  # noqa: E203
            )
            failures += float(fail_cells.sum())
            up_at += 0.5 * (up_ends[1:] + up_ends[:-1])
            failing += fail_cells / h
            survivors = aged * np.where(
                R_now > 0.0,
                ages.R[lo + steps : lo + n + steps]  # noqa: E203
                / np.maximum(R_now, 1e-300),
                0.0,
            )
        else:
            survivors, fail_cells = np.empty(0), np.zeros(steps)

        # The units put into service in this interval: those carried into
        # it, and after the repairs of the units carried on.
        mending, back = _mended(fail_cells, g)
        w = _masses(due, wait - back, held - _running(back, h), steps, h)
        up += float(w @ g.U[::-1])
        failures += float(w @ g.N[::-1])
        up_at += fftconvolve(w[:steps], A_middle)[:steps]
        density = _failing(w, g.N, h)
        failing += density

        # Carried into the next interval: what had not started by the
        # inspection that ends this one, and the repairs going on at it.
        wait, held = _carry(
            wait + mending, held + _running(mending, h), density, g
        )
        # The units up at that inspection, by age: those put into service
        # in this interval, as old as the time since, and those carried
        # on, an interval older.
        fresh = _the_rest(
            fftconvolve(w, put_in)[: steps + 1] * ages.R[steps::-1],
            going - float(wait[0]) - float(survivors.sum()),
        )
        lo_up, by_age = _merge(0, fresh[::-1], lo + steps, survivors)
        up_at_end += float(by_age.sum())
        ages.cover(lo_up + len(by_age))
        old = ages.replace[lo_up : lo_up + len(by_age)]  # noqa: E203
        replaced_here = float(by_age[old].sum())
        replaced += replaced_here
        cycle += (block + 1) * T * replaced_here
        kept = np.where(old, 0.0, by_age)
        nonzero = np.flatnonzero(kept > 0.0)
        if nonzero.size:
            lo, aged = lo_up + nonzero[0], kept[nonzero[0] : nonzero[-1] + 1]
        else:
            lo, aged = 0, np.empty(0)

        due = float(wait[0])
        left = due + float(aged.sum())
        if left < _TAIL:
            break
        carried = _Carried(wait / left, lo, aged / left)
        if last is not None and carried.repeats(last, ages):
            if replaced_here <= 0.0:
                raise NotImplementedError(
                    f"Component {node!r}: replaced on condition, some of its "
                    "units never fail and are never replaced, so its cycles "
                    f"do not all end. {_UNSUPPORTED}"
                )
            # The ratio is ``left / going``, and what it falls short of 1 by
            # is what the inspection replaced: ``more`` is the sum of the
            # ratio's powers, and the cycle's length weighs each interval by
            # its end.
            more = left / replaced_here
            up += (up - before_sums[0]) * more
            failures += (failures - before_sums[1]) * more
            up_at += (up_at - before_sums[2]) * more
            failing += (failing - before_sums[3]) * more
            up_at_end += (up_at_end - before_sums[4]) * more
            cycle += T * left * (block + 1 + going / replaced_here)
            replaced += left
            break
        going, last = left, carried
    else:
        raise NotImplementedError(
            f"Component {node!r}: replaced on condition, it fails and is "
            "repaired so many times before an inspection replaces it that "
            f"a cycle could not be followed to its end. {_UNSUPPORTED}"
        )
    # Per interval, in the long run: the sums over a cycle's intervals over
    # the mean number of intervals in a cycle (each cycle ends with one
    # replacement; the sums cover all but a negligible tail of them).
    cycle /= replaced
    up /= replaced
    failures /= replaced
    intervals = cycle / T
    before = min(1.0, up_at_end / replaced / intervals)
    out_for = 1.0 - float(g.replace.cdf(np.zeros(1))[0])
    return ConditionCycle(
        up,
        cycle,
        failures,
        g.grid,
        np.clip(up_at / replaced / intervals, 0.0, 1.0),
        np.maximum(failing / replaced / intervals, 0.0),
        before,
        max(0.0, before - out_for / intervals),
        _replacing(g) / intervals,
        1.0,
    )


class ConditionHead(NamedTuple):
    """How a unit replaced on condition and started from a state reaches its
    first inspection, ``length`` after the start (see ``BlockHead``):
    ``failures(u)``, its expected failures before each ``u`` up to it;
    ``under_way``, the repair or replacement it was in at the start; and
    ``first``, if it was up, the probability that the unit in service at the
    start is still, unfailed, at the inspection, and its age there."""

    length: float
    failures: Callable[[np.ndarray], np.ndarray]
    under_way: Optional[Begun] = None
    first: Optional[Tuple[float, float]] = None


def _head_ages(head: ConditionHead, g, ages: _Ages, up: float) -> np.ndarray:
    """The units put into service since the start that are up at the first
    inspection, with probability ``up``, by age on the grid (``0, h, 2h,
    ...``): one starts after
    each repair (of the failures before the inspection, in cells of the
    grid's step back from it, each repair integrated exactly over its
    cell), and after the repair or replacement going on at the start; it is
    up at the inspection, of age ``a``, if it has not failed since,
    ``R(a)``. Half of each cell's starts go to each of its ends, and the
    total is the probability that such a unit is up there."""
    from scipy.signal import fftconvolve

    h = g.h
    cells = max(1, int(np.ceil(head.length / h - 1e-9)))
    edges = np.maximum(head.length - h * np.arange(cells + 1), 0.0)
    counts = np.asarray(head.failures(edges), dtype=float)
    late = np.maximum(counts[:-1] - counts[1:], 0.0) / h
    ending = np.diff(g.done)[:cells]
    # The starts by each edge back from the inspection: the failures before
    # it whose repairs are over by then.
    started = np.zeros(cells + 1)
    started[:cells] = fftconvolve(late, ending[::-1])[
        cells - 1 : 2 * cells - 1
    ]
    if head.under_way is not None:
        started += 1.0 - head.under_way.lasts(edges)
    within = np.maximum(started[:-1] - started[1:], 0.0)
    masses = np.zeros(cells + 1)
    masses[:-1] += 0.5 * within
    masses[1:] += 0.5 * within
    ages.cover(cells)
    return _the_rest(masses * ages.R[: cells + 1], up)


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

    grid: object
    ages: _Ages


def _followed(stretches, head: Optional[ConditionHead], life):
    """A unit replaced on condition followed from one inspection to the
    next (see ``condition_availability``), each interval on its own
    ``_Stretch``: the same again and again on a period, one for each
    stretch between given times. Yields each as an ``_Interval``, with the
    probability up at its starting inspection, and what was carried past
    that inspection (``_Carried``): the repairs and replacements still
    going on, as in ``_block_replacement._followed``, and the units kept."""
    from scipy.signal import fftconvolve

    made: dict = {}

    def of(g):
        """What a grid's intervals take, worked out once for each: the
        units put into service after one is (itself, and one after each
        repair), and the probability that a replacement at the interval's
        start is still going on, with its integral."""
        if id(g) not in made:
            renewals = np.diff(g.renewals)
            put_in = np.zeros(g.steps + 1)
            put_in[0] = 1.0
            put_in[:-1] += 0.5 * renewals
            put_in[1:] += 0.5 * renewals
            made[id(g)] = (
                put_in,
                g.replace.lasts(g.rho),
                g.replace.in_progress(g.rho),
            )
        return made[id(g)]

    def inspect(ages: _Ages, lo_up: int, by_age: np.ndarray, first):
        """The inspection: the units up at it by age on the grid (from
        ``lo_up``), and the first unit at its exact age; those old enough
        are replaced. Returns the probability replaced, inspected, the
        units kept by age, and the first unit if kept."""
        ages.cover(lo_up + len(by_age))
        old = ages.replace[lo_up : lo_up + len(by_age)]  # noqa: E203
        inspected = float(by_age.sum())
        replaced = float(by_age[old].sum())
        kept = np.where(old, 0.0, by_age)
        nonzero = np.flatnonzero(kept > 0.0)
        lo, aged = 0, np.empty(0)
        if nonzero.size:
            lo = lo_up + int(nonzero[0])
            aged = kept[nonzero[0] : nonzero[-1] + 1]  # noqa: E203
        if first is not None:
            chance, age = first
            inspected += chance
            if ages.replaces(np.array([age]))[0]:
                replaced += chance
                first = None
            elif chance <= 0.0:
                first = None
        return replaced, inspected, lo, aged, first

    previous = None
    for stretch in stretches:
        g, ages = stretch.grid, stretch.ages
        steps, h, T = g.steps, g.h, g.interval
        put_in, going_on, its_time = of(g)
        if previous is None and head is None:
            # The first interval: put into service new at 0, no inspection.
            wait = begun = held = np.zeros(g.length + 1)
            replaced, inspected = 0.0, 0.0
            lo, aged, first = 0, np.empty(0), None
        elif previous is None:
            assert head is not None
            wait, begun, held = _head_start(head, g)
            up = 1.0 - float(wait[0] + begun[0])
            up -= head.first[0] if head.first else 0.0
            replaced, inspected, lo, aged, first = inspect(
                ages, 0, _head_ages(head, g, ages, up), head.first
            )
        else:
            # The inspection that ends the last interval, judged on this
            # one's grid of ages.
            last, lo_up, by_age, after = previous
            if last is not g:
                lo_up, by_age = _regrid(lo_up, by_age, last.h, h)
                wait, begun, held = _onto(wait, begun, held, last, g)
            replaced, inspected, lo, aged, first = inspect(
                ages, lo_up, by_age, after
            )
        carried = _Carried(np.array([wait, begun]), lo, aged, first)
        cells = np.zeros(steps)
        survivors = np.empty(0)
        if aged.size:
            # The units the inspection kept, by age.
            n = len(aged)
            ages.cover(lo + n + steps)
            R_now = ages.R[lo : lo + n]  # noqa: E203
            weight = np.where(R_now > 0.0, aged / np.maximum(R_now, 1e-300), 0)
            cells += _kept_failing(ages, lo, weight, steps)
            survivors = weight * ages.R[lo + steps : lo + n + steps]  # noqa
        after = None
        if first is not None:
            # The unit in service at the start, at its exact age.
            chance, age = first
            failed = chance * _cdf_from(life, age)(g.grid)
            cells += np.maximum(np.diff(failed), 0.0)
            alive = _values(life.sf, np.array([age, age + T]))
            after = (chance * float(alive[1] / alive[0]), age + T)
        mending, back = _mended(cells, g)
        begun = begun + replaced * going_on
        held = held + replaced * its_time
        # Put into service in the interval: all but those kept.
        kept = float(aged.sum()) + (first[0] if first else 0.0)
        w = _masses(
            1.0 - kept,
            wait + begun - back,
            held - _running(back, h),
            steps,
            h,
        )
        failed = (
            wait[: steps + 1]
            + mending[: steps + 1]
            + fftconvolve(w, g.D)[: steps + 1]
        )
        density = _failing(w, g.N, h)
        failures = np.concatenate([[0.0], np.cumsum(density * h + cells)])
        yield _Interval(g, failed, replaced, failures, inspected), carried
        wait, held = _carry(
            wait + mending, held + _running(mending, h), density, g
        )
        begun = _later(begun, g)
        # The units up at the inspection that ends the interval, by age:
        # those put into service in it, as old as the time since, and those
        # kept, an interval older.
        kept = float(survivors.sum()) + (after[0] if after else 0.0)
        fresh = _the_rest(
            fftconvolve(w, put_in)[: steps + 1] * ages.R[steps::-1],
            1.0 - float(wait[0] + begun[0]) - kept,
        )
        lo_up, by_age = _merge(0, fresh[::-1], lo + steps, survivors)
        previous = (g, lo_up, by_age, after)


def condition_availability(
    life,
    repair,
    duration,
    interval: float,
    threshold: float,
    horizon: float,
    node=None,
    head: Optional[ConditionHead] = None,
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
    head : ConditionHead, optional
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
    g = _grid(life, repair, duration, interval, node, starts=True)
    assert g.renewals is not None and g.done is not None  # starts=True
    steps, T = g.steps, g.interval
    ages = _Ages(life, g.h, T, threshold, older_than)
    ages.cover(steps)
    most = max(3, _MAX_VALUES // (steps + 1))
    count = (
        int(np.floor(horizon / T)) + 1 if np.isfinite(horizon) else most + 1
    )
    stretch = _Stretch(g, ages)
    intervals: List[_Interval] = []
    settled = False
    last: Optional[_Carried] = None
    following = _followed((stretch for _ in range(count)), head, life)
    for each, carried in following:
        if (
            len(intervals) >= 2
            and last is not None
            and carried.repeats(last, ages)
        ):
            settled = True
            break
        if len(intervals) == most:
            raise NotImplementedError(
                f"Component {node!r}: replaced on condition, its "
                f"availability has not settled after {most} inspection "
                "intervals, as far as the grid can follow it. "
                f"{_UNSUPPORTED}"
            )
        intervals.append(each)
        last = carried
    return _availability(intervals, settled, _begun_before(head))


def condition_plan_availability(
    life,
    repair,
    duration,
    lengths,
    threshold: float,
    node=None,
    head: Optional[ConditionHead] = None,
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
    grid: the repairs and replacements still going on (``_onto``), and the
    units the inspection kept, by age, each age's mass split between the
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
    from ._block_replacement import _MAX_LAST_STEPS, _MIN_STEPS, _steps

    count = len(lengths)
    open_end = last_like is not None
    made: dict = {}
    stretches = []
    for k, length in enumerate(lengths):
        steps = None
        if last_like is not None and k == count - 1:
            wanted = _steps(life, last_like) * length / last_like
            steps = int(np.clip(np.ceil(wanted), _MIN_STEPS, _MAX_LAST_STEPS))
        # The time its starting inspection looks ahead to: none at the
        # plan's last.
        ahead = np.inf if open_end and k == count - 1 else float(length)
        key = (float(length), steps, ahead)
        if key not in made:
            g = _grid(
                life, repair, duration, length, node, starts=True, steps=steps
            )
            ages = _Ages(life, g.h, ahead, threshold, older_than)
            ages.cover(g.steps)
            made[key] = _Stretch(g, ages)
        stretches.append(made[key])
    return _stretches(_followed(stretches, head, life), head)
