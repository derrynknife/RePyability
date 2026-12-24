"""How many failures and planned replacements a part has in a window, run to
failure or replaced at an age (UC-8 and UC-98 of this package's
``README.md``): the chance of each pair of numbers.

A new part fails at an age below ``T`` (chance ``q = F(T)``) or is replaced
at ``T`` (chance ``p = R(T)``); run to failure is ``T`` infinite. A planned
cycle has a fixed length, so the time that ``i`` failure cycles and ``j``
planned ones take is the failure cycles' total plus ``j T``, whatever their
order: the ``C(i + j, j)`` orders share one distribution. So the totals of
``1, 2, ...`` failure cycles are worked out once each, and a number of
planned replacements only says where they are read.

**From the start of the window.** Its first event is a failure or a planned
replacement. ``A_1`` is when it is a failure, and ``A_i`` the ``i``-th
failure's time with every failure since then and no planned replacement
counted; ``D_0`` is when it is a planned replacement, and ``D_i`` the same
for ``i`` failures after it. With ``U`` the last renewal's time, had there
been no planned replacement but the first, ``j`` more leave the part in at
the window's end ``v = W - U - j T`` old, which it is if ``0 <= v < T``::

    P(i, j) = C(i - 1 + j, j) p^j int A_i(dU) R(v)          (first a failure)
            + C(i + j - 1, i) p^(j - 1) int D_i(dU) R(v)    (``j - 1`` more)

Each is a sum of positive terms, the chance of a renewal and the chance that
the part it puts in lasts: nothing is taken from anything, so a small chance
keeps its digits, and what cannot happen has the chance 0.

**What is in at the start** is known, the part in now or one its planned
replacements alone have put in, or was put in after a failure, at any age
below ``T`` (``ages``). Those ages are what the same sum gives for the window
from now to the start, with the parts in at its end told apart by their age
``v`` and not by the counts. When the parts known are replaced is the plan's
to say, and which of the windows each time is in (``Cut``): one that is put in
just as a window ends has run nothing by then, and many of a steep life fail
in the first moments.

**On the grid.** The grid's step ``h`` goes into ``T``, and its points are
counted back from the window's end, so that every total, whatever the
planned replacements after it, leaves an age on a point. A total is kept as
its chance in each cell. A failure cycle is a new part's, its failures in
each cell shared between the cell's two ends so as to keep their mean
(``_New.shares``): the shares are differences of the life's means over the
cells, which are integrals as exact as the life is, however steeply it
starts. A known part's first event has its right chance in each cell, some of
which is put in the cell beside so as to keep its mean time
(``_Window.placed``); that none comes is exact. So a sum of cycles has the
right chance and the right mean, and is spread by a share of ``h ** 2`` too
much: the error of every chance falls as ``h ** 2``.

``_window_cost.in_the_limit`` halves the step until that error is small
against every chance.
"""

import math
from copy import copy
from fractions import Fraction
from functools import cached_property
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from scipy import fft
from scipy.special import betainc, gammaln

from repyability.maintenance._dead_on_arrival import working
from repyability.maintenance._decisions import _failed_at, _survival_at
from repyability.utils.vectors import just_before

#: The numbers of failures are followed until the chance of more is below
#: this.
_LEAST = 1e-16
#: The most failures in a window the numerical route follows.
_MAX_COUNT = 5_000
#: The most parts of a replacement age a time is looked for among.
_COMMON = 5_000
#: Two times this share of a step apart are one: a sum of so many steps rounds
#: by less.
_ONE = 1e-9
#: A chance of failing at one instant above this is one.
_JUMP = 1e-12


class Cut(NamedTuple):
    """A window, cut where the plan replaces the parts in it that do not fail.
    The one in at its start was ``age`` old when its own time started, and is
    in the window from ``start`` to ``end`` of that; each one after it, put in
    new, is in it for one of ``lengths``."""

    age: float
    start: float
    end: float
    lengths: np.ndarray = np.empty(0)

    @property
    def length(self) -> float:
        """The whole window's."""
        return self.end - self.start + float(np.sum(self.lengths))


class Ages(NamedTuple):
    """The other parts there can be in at a window's start: ``put_in``, the
    chance that one was put in, after a failure, so long before it (by the
    cells of the grid)."""

    put_in: np.ndarray


class _New:
    """A new part under age replacement at ``T`` (``inf``: run to failure),
    on the cells of a grid of step ``h`` over its ages: those below ``T``,
    or the first ``cells``."""

    def __init__(
        self, model, T: float, h: float, cells: int, jumps: np.ndarray
    ):
        from repyability.rbd._measures import guaranteed, life_edges
        from repyability.rbd._point_availability import knots

        self.model, self.T, self.h = working(model), T, h
        self.sure = guaranteed(model)
        finite = math.isfinite(T)
        self.cells = round(T / h) if finite else cells
        # Where the life may start to fail, with no bound: it is integrated
        # piece by piece closing in on those, and at its quantiles (and where
        # many fail at once).
        edges = life_edges(model)
        starts = np.append(0.0, [] if edges is None else edges)
        closing = np.append(0.0, h * 0.5 ** np.arange(45.0))
        self.splits = np.concatenate(
            [knots(model), jumps, np.add.outer(starts, closing).ravel()]
        )
        self.marks = np.union1d(starts, jumps)
        # Where many fail at one instant, a part put in then is to be told
        # from one put in a moment after it, which many of a steep life are:
        # no new part is taken to fail in its first step, but as it ends.
        self.soonest = h if jumps.size else 0.0
        self.p = float(self.lasts(T)) if finite else 0.0
        self.q = float(self.failed(T)) if finite else 1.0
        self.mean_failed, self.mean_lasts = self.by_ages(0.0, self.cells)
        self.shares = self._shares()
        self._spectrum = (0, np.empty(0))

    def _age(self, x) -> np.ndarray:
        """The age ``x`` or, apart from it by rounding alone, that at which
        the life may start to fail, or many fail at once."""
        for mark in self.marks:
            x = np.where(np.abs(x - mark) <= _ONE * self.h, mark, x)
        return x

    def lasts(self, x) -> np.ndarray:
        """The chance that a new part gets to the age ``x``, unreplaced."""
        age = self._age(x)
        soon = age < self.soonest * (1.0 - _ONE)
        return np.where(soon, 1.0, _survival_at(self.model, age))

    def failed(self, x) -> np.ndarray:
        """The chance that a new part fails by the age ``x``, unreplaced."""
        age = self._age(x)
        soon = age < self.soonest * (1.0 - _ONE)
        return np.where(soon, 0.0, _failed_at(self.model, age))

    @cached_property
    def aged(self) -> "_New":
        """The part as its life is, for one that has got to some age."""
        out = copy(self)
        out.soonest = 0.0
        return out

    def means(
        self, chance, first: float, cells: int, least: float = 0.0
    ) -> np.ndarray:
        """The mean of a ``chance`` by age over each of so many cells from
        ``first`` on, which may bend at ``least``."""
        from repyability.rbd._point_availability import _cell_integrals

        edges = self._age(first + self.h * np.arange(cells + 1))
        splits = np.append(self.splits, [least, self.T])
        # (Over each cell as wide as rounding leaves it, or a chance that
        # does not change from one to the next would seem to.)
        return _cell_integrals(chance, edges, splits) / np.diff(edges)

    def by_ages(
        self, first: float, cells: int, least: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The mean chances, over each of so many cells of ages from
        ``first`` on (those below ``least`` taken as it), that a new part has
        failed by then, replaced at ``T`` if it has not, and that it has
        not."""
        failed, lasts = np.full(cells, self.q), np.full(cells, self.p)
        young = cells
        if math.isfinite(self.T):
            # (Past ``T`` neither changes.)
            young = min(
                int(math.ceil((self.T - first) / self.h - _ONE)), cells
            )
        if young <= 0:
            return failed, lasts
        for out, chance in ((failed, self.failed), (lasts, self.lasts)):
            out[:young] = self.means(
                lambda x: chance(np.clip(x, least, self.T)),
                first,
                young,
                least,
            )
        return failed, lasts

    def in_at(self, first: float, cells: int) -> np.ndarray:
        """The mean chance that a new part is in at those ages."""
        return self.means(
            lambda x: np.where(x < self.T, self.lasts(x), 0.0), first, cells
        )

    def _shares(self) -> np.ndarray:
        """The failures of a new part as chances at the grid's points, each
        cell's shared between its ends so that their mean age is kept: a
        cell's mean chance of having failed is the share of its start, and
        what is left of its end's is the end's. (As a share of ``q``.)"""
        failed = np.append(0.0, self.mean_failed)
        lasts = np.append(1.0, self.mean_lasts)
        if math.isfinite(self.T):
            failed, lasts = np.append(failed, self.q), np.append(lasts, self.p)
        gained = between((failed[:-1], lasts[:-1]), (failed[1:], lasts[1:]))
        return gained / self.unit

    @property
    def unit(self) -> float:
        """What each failure cycle's chances are kept divided by: those of
        many cycles of a rare failure would underflow."""
        return self.q if self.q > 0.0 else 1.0

    def one_more(self, totals: np.ndarray) -> np.ndarray:
        """``totals`` with one more failure cycle after them."""
        cells = totals.size
        ages = np.flatnonzero(self.shares[:cells])
        if ages.size == 1:
            # (All fail at one age, and all the totals are so much later: a
            # transform's rounding would have some that cannot be.)
            later = np.zeros(cells)
            later[ages[0] :] = totals[: cells - ages[0]]
            return self.shares[ages[0]] * later
        size = fft.next_fast_len(2 * cells, real=True)
        if self._spectrum[0] != cells:
            self._spectrum = (cells, fft.rfft(self.shares[:cells], size))
        together = fft.rfft(totals, size) * self._spectrum[1]
        return fft.irfft(together, size)[:cells]


def between(before, by) -> np.ndarray:
    """The rise of a chance from one of its values to a later one, each given
    with what is left of it, ``(failed, left)``: from the first where it is
    under a half, as a small one keeps its digits, and else the second."""
    (failed, left), (failed_by, left_by) = before, by
    return np.maximum(
        np.where(failed_by <= 0.5, failed_by - failed, left - left_by), 0.0
    )


def orders(cycles, chosen, p: float, log_more: float) -> np.ndarray:
    """``C(cycles, chosen) p^(cycles - chosen) exp(log_more)``, for an array
    of ``cycles``: the ways to place the failures among them, each with the
    chance of its planned replacements."""
    planned = cycles - chosen
    if p == 0.0:
        return np.where(planned == 0, math.exp(log_more), 0.0)
    ways = gammaln(cycles + 1.0) - gammaln(chosen + 1.0)
    ways = ways - gammaln(planned + 1.0)
    return np.exp(ways + planned * math.log(p) + log_more)


class _Window:
    """The grid over a window of ``length``, its points counted back from its
    end: a cell before the window, one that it has the last ``short`` of, and
    those after. Only the first ``cells`` of all it has (``whole``) are
    followed, where the totals end long before it does (``reach``). The
    parts it leaves in may be followed to a later end, so long ``after`` it."""

    def __init__(
        self, new: _New, length: float, reach: float, after: float = 0.0
    ):
        self.new, self.length, self.after, h = new, length, after, new.h
        within = max(int(math.ceil(length / h - _ONE)), 1)
        self.short = length - (within - 1) * h
        if abs(self.short - h) <= _ONE * h:
            self.short = h  # (apart by rounding alone)
        self.whole = within + 1
        self.cells = min(
            self.whole, int(math.ceil(min(reach, length) / h)) + 2
        )
        #: Where the grid starts, from the window's start.
        self.first = self.short - 2.0 * h
        #: The ages there can be at the end, in cells.
        self.ages = new.cells if math.isfinite(new.T) else self.whole
        #: Its end and the later one, in cells after its end.
        self.ends = {0}
        if math.isfinite(new.T) and abs(after / h - round(after / h)) <= _ONE:
            self.ends.add(round(after / h))

    def fails(self, new: _New, put_in: float) -> np.ndarray:
        """The chance that a ``new`` part put in at ``put_in`` (from the
        window's start: before it, if less than 0) fails in each cell,
        ``placed``."""
        first, now = self.first - put_in, max(-put_in, 0.0)
        ages = first + new.h * np.arange(self.cells + 1)
        ages = np.clip(ages, now, new.T)
        failed, lasts = new.failed(ages), new.lasts(ages)
        start, end = (failed[:-1], lasts[:-1]), (failed[1:], lasts[1:])
        # A cell's mean chance of having failed says how far on in it, at the
        # mean, its failures come.
        mean = new.by_ages(first, self.cells, now)
        later = 0.5 * (between(mean, end) - between(start, mean))
        first_cell = round((new.sure - first) / new.h)
        if first_cell >= 0 and self._sure_to_fill(put_in + new.sure):
            # None is placed before the first moment that it can fail.
            later[first_cell:] = np.maximum(later[first_cell:], 0.0)
        return self.placed(between(start, end), later)

    def _sure_to_fill(self, time: float) -> bool:
        """Whether from ``time`` to the window's end, or to the later one, is
        just as long as some guaranteed lives, one at least, and some
        intervals: were it any longer, one more failure would have room."""
        sure, T = self.new.sure, self.new.T
        if not sure > 0.0:
            return False
        for left in (self.length - time, self.length + self.after - time):
            planned = np.arange(left // T + 1.0) * T if T < math.inf else 0.0
            failed = np.asarray(left - planned)
            lives = np.round(failed / sure)
            near = np.abs(failed - lives * sure) <= _ONE * self.new.h
            if np.any(near & (lives >= 1.0)):
                return True
        return False

    def placed(self, chances: np.ndarray, later: np.ndarray) -> np.ndarray:
        """The ``chances`` of an event in each cell, with some of each cell's
        in the one beside it, so that its mean time is kept: what comes next
        starts in a cell at any time alike. ``later`` is how much later than
        its middle the mean is, in cells, times the chance. None is placed
        past the window's end, or a whole number of intervals before it or
        the later one: one planned replacement more, or less, would have
        room."""
        later = np.clip(later, -0.5 * chances, 0.5 * chances)  # (but rounding)
        later[np.abs(later) <= _ONE * chances] = 0.0
        for end in self.ends:
            ages = end + self.whole - 1 - np.arange(self.cells)
            later[(ages % self.ages == 0) & (later > 0.0)] = 0.0
            later[((ages + 1) % self.ages == 0) & (later < 0.0)] = 0.0
        out = chances - np.abs(later)
        out[1:] += np.maximum(later[:-1], 0.0)
        out[:-1] += np.maximum(-later[1:], 0.0)
        return out

    def by_age(self, totals: np.ndarray) -> Tuple[int, np.ndarray]:
        """``totals`` by the age (a column a cell) that they, and each number
        of planned replacements after them (a row, the first of them given),
        leave the part in at the end."""
        back = self.whole - self.cells
        first, skipped = divmod(back, self.ages)
        rows = -(-(skipped + self.cells) // self.ages)
        out = np.zeros(rows * self.ages)
        out[skipped : skipped + self.cells] = totals[::-1]
        return first, out.reshape(rows, self.ages)


class _First:
    """The first event of a window, by cell: a failure (``failure``) or a
    planned replacement (``planned``) of a part put in after a failure; and
    of the part whose age is known, that it is replaced at ``due``
    (``replaced``, the chance), its failures among the others'. ``none`` is
    the chance of no event.

    The ``chance`` is that the part known was put in when it was, which times
    the chance that a new one gets to its age is that of it being in, and
    ``lasted`` is that of the last one ``cut`` has."""

    def __init__(
        self, window: _Window, cut: Cut, chance: float, ages: Optional[Ages]
    ):
        new, age = window.new, cut.age + cut.start
        now = new.aged if cut.age else new
        self.failure = chance * window.fails(now, -age)
        self.planned = np.zeros(window.cells)
        self.due = cut.end - cut.start
        #: The planned replacements in the window if nothing fails in it.
        self.chain = len(cut.lengths)
        self.replaced, self.none = 0.0, 0.0
        if self.chain:
            self.replaced = chance * float(new.lasts(max(age, new.T)))
            self.lasted = self.replaced * new.p ** (self.chain - 1)
        else:
            self.lasted = chance
            self.none = chance * float(now.lasts(cut.age + cut.end))
        if ages is not None:
            self._put_in(window, ages.put_in)

    def _put_in(self, window: _Window, put_in: np.ndarray) -> None:
        """The first events of the parts ``put_in`` before the start."""
        new, cells, m = window.new, window.cells - 1, put_in.size
        failure, planned = np.zeros(cells + 1), np.zeros(cells + 1)
        # Over a cell of ages at the start, the mean chance of having failed
        # by each of the window's points (those of the ages so many cells
        # on), and of not having.
        part = window.short / new.h
        failed, lasts = new.by_ages(window.short, m + cells)
        now = new.mean_failed[:m], new.mean_lasts[:m]
        failure[1] = put_in @ between(now, (failed[:m], lasts[:m]))
        self.none += put_in @ new.in_at(window.length, m)
        if cells > 1:
            each = slice(0, m + cells - 2)
            by = slice(1, m + cells - 1)
            fails = between(
                (failed[each], lasts[each]), (failed[by], lasts[by])
            )
            size = fft.next_fast_len(m + fails.size, real=True)
            together = fft.rfft(put_in[::-1], size) * fft.rfft(fails, size)
            later = fft.irfft(together, size)[m - 1 : m + cells - 2]
            failure[2:] = np.maximum(later, 0.0)
        if new.p > 0.0:
            # Those that last are replaced as they reach ``T``: a cell of
            # ages is a cell from the start, which two of the window's share.
            due = np.zeros(max(new.cells, cells) + 1)
            due[new.cells - m : new.cells] = new.p * put_in[::-1]
            planned[1:] = part * due[:cells]
            planned[2:] += (1.0 - part) * due[: cells - 1]
        # (In the first cell, at any time alike since the window's start.)
        later = np.zeros(cells + 1)
        later[1] = 0.5 * (1.0 - part)
        self.failure += window.placed(failure, later * failure)
        self.planned += window.placed(planned, later * planned)


class _Totals(NamedTuple):
    """The totals of the cycles that end in the window: after ``failures``
    failures and at least ``planned`` planned replacements (the first event,
    if it is one), by the age they leave (``rows``, one for each further
    number of planned replacements from ``more`` on), and the ``weights`` of
    those rows: their orders."""

    failures: int
    planned: int
    more: np.ndarray
    rows: np.ndarray
    weights: np.ndarray


def _once(failures: int) -> float:
    """So many failures come in one way alone."""
    return 1.0


def _followed(
    window: _Window, first: _First, ways: Callable[[int], float] = _once
):
    """The ``_Totals`` of every number of failures in the window, but for
    those that no failure and no part put in after one has a share in. They
    end once the chance of more, times the ``ways`` it is to be counted, is
    next to none."""
    new, known = window.new, np.zeros(window.cells)
    if first.chain and first.replaced > 0.0:
        # The first failure of the parts put in from ``due`` on.
        known = first.replaced / new.unit * window.fails(new, first.due)
    either = [(0, first.failure)]
    if new.p > 0.0:
        either.append((1, first.planned))
    for planned, totals in either:
        # Cycles after the first event: ``i`` of them fail.
        failed, i = 1 - planned, 0
        while True:
            start, rows = window.by_age(totals)
            more = start + np.arange(len(rows))
            log_unit = i * math.log(new.unit)
            weights = orders(i + more, i, new.p, log_unit)
            yield _Totals(failed + i, planned, more, rows, weights)
            # The chance of so many failures: the last cycle but the planned
            # ones after it is one. Where the totals have all ended long
            # before the window does, a binomial's tail.
            by = np.cumsum(rows.sum(axis=1)[::-1])[::-1]
            likely = float(by[0])
            if i:
                ended = orders(i - 1 + more, i - 1, new.p, log_unit)
                likely = float(ended @ by)
                if start:
                    likely += float(betainc(i, start, new.q))
            coming = bool(planned) and i == 0 and known.any()
            likely *= ways(failed + i)
            if new.q == 0.0 or (likely < _LEAST and not coming):
                break
            if i >= _MAX_COUNT:
                raise _too_many()
            totals = new.one_more(totals)
            if coming:
                totals = totals + known
            i += 1


def _common_step(step: float, least: float, T: float, times) -> float:
    """The greatest step up to ``step`` that goes into ``T`` and into each of
    ``times`` that is a multiple of a share of ``T``, where one of ``least``
    or more does."""
    parts = 1
    for time in times:
        share = Fraction(time / T).limit_denominator(_COMMON)
        together = math.lcm(parts, share.denominator)
        alike = abs(float(share) * T - time) <= 1e-11 * (time + T)
        if alike and T >= least * together:
            parts = together
    return T / (parts * math.ceil(T / (parts * step) - _ONE))


def _too_many() -> NotImplementedError:
    return NotImplementedError(
        f"More than {_MAX_COUNT} failures in the window are likely: the "
        "numerical route stops there. Use method='simulate'."
    )


class Cycles:
    """The cycles of parts of one life under age replacement at ``every``
    (``inf``: run to failure): ``counts`` in a window, on a grid whose step
    is one that ``step`` gives or such a one halved. ``span`` is the latest a
    window may end, on the longest of the parts' clocks: set it before the
    first count."""

    def __init__(self, model, every: float):
        self.model, self.every, self.span = model, every, 0.0
        self._new: Dict[float, _New] = {}

    def step(self, most: float, times=(), finest: float = math.inf) -> float:
        """The greatest step up to about ``most`` that goes into the
        replacement age, the guaranteed life and the ``times`` that matter,
        where they have a common measure not far below it (or, run to
        failure, into the guaranteed life). Many new parts may fail in the
        first moments after a planned replacement, and where a window starts
        or ends just as long after one as a part's own age, none of those may
        be counted on the wrong side of it. Where many fail at once, at a time
        that is on the grid too, the step may be as short as ``finest``."""
        from repyability.rbd._measures import life_edges
        from repyability.rbd._point_availability import on_grid

        edges = life_edges(self.model)
        sure = 0.0 if edges is None or not edges.size else float(edges[0])
        times, least = [sure, *self.jumps, *times], 0.125 * most
        if self.jumps.size:
            least = min(least, finest)
        if math.isfinite(self.every):
            return _common_step(most, least, self.every, times)
        if self.jumps.size:
            return _common_step(most, least, float(self.jumps[0]), times)
        return on_grid(most, sure)

    @cached_property
    def jumps(self) -> np.ndarray:
        """The times at which many of a life that works as it is put in fail
        at once, as all of one that is always the same do."""
        from repyability.rbd._mean_lifetime import model_breaks

        life, at = working(self.model), model_breaks(self.model)
        return at[
            _failed_at(life, at) - _failed_at(life, just_before(at)) > _JUMP
        ]

    def shortest(self, cut: Cut) -> float:
        """The shortest time that some chance of the window turns on: what
        whole intervals, and then guaranteed lives, leave of it (and of the
        time to its end since the part known was new), or pass it by."""
        from repyability.rbd._measures import guaranteed

        last = cut.lengths[-1] if cut.lengths.size else cut.age + cut.end
        out = [cut.length]
        for time in (last, cut.length):
            for whole in (self.every, guaranteed(self.model)):
                if 0.0 < whole < math.inf:
                    time = time % whole
                    out += [time, whole - time]
        some = (time for time in out if time > 1e-12 * (last + cut.length))
        return min(some, default=math.inf)

    def new(self, h: float) -> _New:
        """A new part, on the grid of step ``h``."""
        if h not in self._new:
            cells = int(math.ceil(self.span / h)) + 2
            self._new[h] = _New(self.model, self.every, h, cells, self.jumps)
        return self._new[h]

    @cached_property
    def _reach(self) -> float:
        """How long the totals of the most failures there can be may last:
        ``i`` of them no longer than ``i`` intervals, and the first event's."""
        T = self.every
        if math.isinf(T):
            return math.inf
        # The chance of ``i`` failures or more is at most that of ``i``
        # before one more planned replacement than the span has room for.
        i = np.arange(1, _MAX_COUNT + 1)
        fails = float(_failed_at(working(self.model), T))
        rare = betainc(i, self.span // T + 1, fails) < _LEAST
        return (float(i[rare][0]) + 3.0) * T if rare.any() else math.inf

    def _at(self, new: _New, so_far: Cut, after: float) -> Tuple[float, Ages]:
        """The parts there can be in once the time ``so_far`` from now is
        over, for a window that ends so long ``after`` it: the chance of the
        one known, and the others' ages."""
        window = _Window(new, so_far.length, self._reach, after)
        first = _First(window, so_far, self._in_now(new, so_far), None)
        put_in = np.zeros(window.ages)
        for some in _followed(window, first):
            if some.failures:
                put_in += some.weights @ some.rows
        return first.lasted, Ages(np.maximum(put_in, 0.0))

    @staticmethod
    def _in_now(new: _New, cut: Cut) -> float:
        """The chance of the part in now, which has lasted to its age."""
        return 1.0 / float(new.aged.lasts(cut.age))

    def counts(
        self,
        cut: Cut,
        h: float,
        so_far: Optional[Cut] = None,
        ways: Callable[[int], float] = _once,
    ) -> np.ndarray:
        """``P[i, j]``: the chance of ``i`` failures and ``j`` planned
        replacements in the window ``cut`` has, which starts now or after
        the time ``so_far``, on the grid of step ``h``: of as many failures
        as have a chance worth following, for each of the ``ways`` that so
        many of them are to be counted."""
        new = self.new(h)
        window = _Window(new, cut.length, self._reach)
        chance, ages = self._in_now(new, cut), None
        if so_far is not None:
            chance, ages = self._at(new, so_far, cut.length)
        first = _First(window, cut, chance, ages)
        found: List[Tuple[int, np.ndarray, np.ndarray]] = [
            (0, np.zeros(1, dtype=int), np.array([first.none]))
        ]
        if first.chain:
            # The known part's planned replacements, and no failure.
            lasts = first.lasted * float(new.lasts(cut.lengths[-1]))
            found.append((0, np.array([first.chain]), np.array([lasts])))
        for some in _followed(window, first, ways):
            lasts = some.rows @ new.mean_lasts[: window.ages]
            found.append(
                (
                    some.failures,
                    some.planned + some.more,
                    some.weights * lasts,
                )
            )
        failures = 1 + max(i for i, _, _ in found)
        planned = 1 + max(int(j[-1]) for _, j, _ in found)
        P = np.zeros((failures, planned))
        for i, j, chances in found:
            P[i, j] += np.maximum(chances, 0.0)
        most, last = (np.flatnonzero(P.any(axis=k))[-1] for k in (1, 0))
        return P[: most + 1, : last + 1]
