"""Units under age replacement that run to plan, followed by themselves.

Under age replacement the units that each reach their age, one after another,
are maintained at nearly fixed times (``_point_availability.ChainDips``), and
a new one is put in as each maintenance is over: at that time exactly, for a
maintenance of a fixed time or none, and else within the spread of a few of
them, which may be far less than a step of the unit's grid. So its failures
and repairs start there, and stop an age later, all at once, as the next is
put in; and a unit that has failed soon after it was put in, and is back, comes
to its age soon after the others do. The unit's curve bends at every one of
those times as sharply as it does at 0 (where it has its early grids), and a
grid that spreads what starts and stops there over a step either side was off
by a tenth and more within that step.

So the units on schedule are kept out of the grid, as their maintenance is,
until each has failed and been repaired once: what is worked out for one unit
from when it is put in (``Own``, by ``unit_curve`` alone, with its early grids)
is summed over all of them (``Following``), each from the times its start may
be at (``Late``). That leaves the grid the units that came after a
failure: those that fail again, and the maintenance of those that have failed
twice, which fall at times spread over two lives. Once the maintenance times
have spread the starts over many steps of the grid (``resolved``), it follows
the rest of those on schedule as well as it does these.

The first of them may be put in later than 0: as what is left of a down time
at 0 is over; and, where a unit may be dead on arrival, once one that is not
is in, as after each maintenance (``_dead_on_arrival``, which has a unit under
no age replacement followed so too, from its first repairs).

A repair may outlast the age many times over. Its survival function is then
brought smoothly to 0 from one age to two (``parted``), and the grid has what
is left, which starts an age after the failure and bends no more than the age
is long.
"""

import functools
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd._first_cells import _AT_A_RATE
from repyability.utils.vectors import just_after, since_dates

#: A unit's life: its CDF, quantiles and density (None: not known).
Life = Tuple[Callable, Any, Optional[Callable]]
#: When starts are late by: some times, the chance of a time between each and
#: the next (or less that, for one below 0), and by how much of itself more
#: likely the last there is than the middle (see ``_Nested.parts``).
Law = Tuple[np.ndarray, np.ndarray, np.ndarray]

#: The least steps an age has on a grid of a unit's own curve.
_STEPS = 64
#: How close ``Tables`` are to what they stand for between their times, as a
#: part of it (unless they are asked for closer), or (for one next to nothing)
#: of the largest values it is made of, whose last digits it is then.
_CLOSE = 1e-5
_LAST_DIGITS = 1e-14
#: And how close the rate at which they change is to theirs, as a part of it:
#: a count that hardly rises is close long before its rate is.
_RATE = 3e-5
#: The last digits of the chance that a unit has failed, as a part of it: what
#: is worked out from it is known to no better, however small.
_LAST_FAILED = 2.0**-50
#: How much sooner than the least step of its curve what is worked out of a
#: unit is told apart from none.
_SOONEST = 1024
#: The least part of that they start at: the few of a life that starts as a
#: small power of the time to have failed sooner count for nothing, and a
#: cubic's terms go as one over the cube of its width, which would have no
#: bound.
_FAR_SOONER = 2.0**-256
#: Where what bends from each of many starts bends, summed over them: how far
#: from where it does from their mean, in their standard deviations.
_AROUND = np.array([-2.0, 0.0, 2.0])
#: Two times are as one if this part of a function's end apart, or less: its
#: integral has no digits left for its mean between them. And any between two
#: this part of it apart, or less, is as likely: nor has the integral of that
#: for how it changes, which is then nothing beside it.
_AS_ONE, _AS_LIKELY = 1e-7, 1e-4
#: Starts that are as one some time after them are not sooner: they are told
#: apart anew for the times up to one so many times shorter, and again.
_SOONER = 32.0
#: The chance of a start so soon after the first that what follows from the
#: ones put in at 0, or as a down time then is over, is not told from none.
_FIRST = 1e-12
#: A grid follows what starts at a time so spread that no ``_RESOLVED`` steps
#: of it have more than one in so many of its chance.
_RESOLVED = 8
#: What follows from late starts is worked out at first ever closer to where
#: it bends, each time by so much, so many times.
_CLOSER = 0.25 ** np.arange(1, 25)
#: The times at once that what follows from late starts is worked out at: few
#: enough for what is worked out to stay where the processor has it at hand.
_AT_ONCE = 32


def _cubic_over(c: Any, u: np.ndarray, times: int) -> np.ndarray:
    """The cubic ``c[0] u**3 + c[1] u**2 + c[2] u + c[3]``, integrated so
    many ``times`` from 0 (-1: its slope)."""
    if times < 0:
        return (3.0 * c[0] * u + 2.0 * c[1]) * u + c[2]
    if times == 0:
        return ((c[0] * u + c[1]) * u + c[2]) * u + c[3]
    return (((c[0] / 4.0 * u + c[1] / 3.0) * u + c[2] / 2.0) * u + c[3]) * u


def _pchip(times: np.ndarray, values: np.ndarray) -> Any:
    """The cubics through the ``values``, which rise or fall only as they do
    (PCHIP). (Where they as good as do not, a slope is too small to divide
    by: it counts as none.)"""
    from scipy.interpolate import PchipInterpolator

    with np.errstate(over="ignore"):
        return PchipInterpolator(times, values)


def _no_steeper(slope: np.ndarray, rise: np.ndarray) -> np.ndarray:
    """The ``slope`` of a cell's cubic at an end of it, where the cell itself
    has a slope of ``rise``: of the same sign, at most three times it, with
    which the cubic rises or falls all the way across the cell, as what it is
    read of does."""
    over = np.abs(slope) > 3.0 * np.abs(rise)
    return np.where(over & (slope * rise > 0.0), 3.0 * rise, slope)


def _cubics(width: np.ndarray, v0, s0, v1, s1) -> np.ndarray:
    """The cubics (see ``_cubic_over``) over cells of these widths, from the
    values ``v0`` and slopes ``s0`` at their starts to those at their ends."""
    return np.array(
        [
            (s0 + s1 - 2.0 * (v1 - v0) / width) / width**2,
            (3.0 * (v1 - v0) / width - 2.0 * s0 - s1) / width,
            s0,
            v0,
        ]
    )


class Tables:
    """Functions of the time since something started, one after another, each
    from 0 to its ``end`` and ``last`` after it.

    ``which`` of them each cell is of, in order, ``left`` when it starts, and
    ``cubic`` what the function is on it, by the time since then (see
    ``_cubic_over``). ``bends`` are the times that each is smooth between, and
    ``jumps`` those at which it may jump: a row of them for each. ``steep``:
    how fast it changes just as a cell starts, where that is without end (0
    where not)."""

    def __init__(
        self,
        which: np.ndarray,
        left: np.ndarray,
        cubic: np.ndarray,
        end: np.ndarray,
        bends: np.ndarray,
        jumps: np.ndarray,
        steep: Optional[np.ndarray] = None,
    ):
        self.end, self.bends, self.jumps = end, bends, jumps
        self._left, self._cubic, self._steep = left, cubic, steep
        first = np.searchsorted(which, np.arange(len(end) + 1))
        self._first, self._final = first[:-1], first[1:] - 1
        # Each function's cells are told apart from the others' on a length
        # of 1 of its own.
        self._place = which + left / end[which]
        right = np.append(left[1:], 0.0)
        right[self._final] = end
        running = _cubic_over(cubic, right - left, 1)
        running = np.append(0.0, np.cumsum(running))
        self._before = running[:-1] - running[first[which]]
        final = self._final
        self.last = _cubic_over(cubic[:, final], end - left[final], 0)
        self.total = running[first[1:]] - running[first[:-1]]

    @staticmethod
    def of(pieces: List[tuple]) -> "Tables":
        """One function, of smooth parts one after another: the times from
        each jump or bend to the next, and the values at them (the last from
        the left), between which it rises or falls only as they do (PCHIP); or
        as fast at them as its rates there, given after those, say."""
        cubics, steep = [], []
        for times, values, *rates in pieces:
            steep.append(np.zeros(len(times) - 1))
            if not rates:
                cubics.append(_pchip(times, values).c)
                continue
            endless = np.isinf(rates[0][:-1])
            steep[-1][endless] = rates[0][:-1][endless]
            width = np.diff(times)
            rise = np.diff(values) / width
            # (A rate may start with no bound.)
            s0, s1 = (
                _no_steeper(np.where(np.isfinite(s), s, 4.0 * rise), rise)
                for s in (rates[0][:-1], rates[0][1:])
            )
            cubics.append(_cubics(width, values[:-1], s0, values[1:], s1))
        left = np.concatenate([piece[0][:-1] for piece in pieces])
        ends = np.array([[0.0, *(piece[0][-1] for piece in pieces)]])
        return Tables(
            np.zeros(len(left), dtype=int),
            left,
            np.concatenate(cubics, axis=1),
            ends[:, -1],
            ends,
            ends,
            np.concatenate(steep),
        )

    @functools.cached_property
    def begins(self) -> np.ndarray:
        """The time up to which there is none of each (0, if there is none
        at all)."""
        some = np.any(self._cubic != 0.0, axis=0)
        least = np.minimum.reduceat(
            np.where(some, self._left, np.inf), self._first
        )
        return np.where(np.isfinite(least), least, 0.0)

    @functools.cached_property
    def _dates(self) -> Tuple[np.ndarray, np.ndarray]:
        """The ``jumps``, in order, each function's on a length of 1 of its
        own, and as they are."""
        which = np.arange(len(self.end))[:, None]
        place = (which + self.jumps / self.end[:, None]).ravel()
        order = np.argsort(place, kind="stable")
        return place[order], self.jumps.ravel()[order]

    def onto(self, k: Any, y: np.ndarray, soon: np.ndarray) -> np.ndarray:
        """Each time ``y``, or that at which the ``k``-th may jump from there
        to ``soon``, a rounding after it."""
        place, jumps = self._dates
        inside = np.clip(soon / self.end[k], 0.0, 1.0)
        last = np.searchsorted(place, k + inside, side="right") - 1
        jump = jumps[np.maximum(last, 0)]
        return np.where(soon >= jump, np.maximum(y, jump), y)

    def read(self, k: Any, y: np.ndarray, times: int) -> np.ndarray:
        """The ``k``-th at each time ``y``, integrated so many ``times`` from
        0 (0 or 1; -1: the rate at which it changes)."""
        end = self.end[k]
        inside = np.clip(y, 0.0, end)
        cell = np.searchsorted(self._place, k + inside / end, side="right") - 1
        cell = np.clip(cell, self._first[k], self._final[k])
        out = _cubic_over(
            [c[cell] for c in self._cubic], inside - self._left[cell], times
        )
        if times > 0:
            past = np.maximum(y - end, 0.0)
            return out + self._before[cell] + self.last[k] * past
        over = y < 0.0
        if times < 0:
            over |= y >= end
            if self._steep is not None:
                steep = self._steep[cell]
                begins = (steep != 0.0) & (inside == self._left[cell])
                out = np.where(begins, steep, out)
        return np.where(over, 0.0, out)

    def alone(self) -> Any:
        """The first, as scipy has it: nothing before 0, and its last value
        from its end on."""
        from scipy.interpolate import PPoly

        end, none = self.end[0], np.zeros((4, 1))
        after = np.array([[0.0], [0.0], [0.0], [self.last[0]]])
        return PPoly(
            np.concatenate([none, self._cubic, after], axis=1),
            np.concatenate([[-end], self._left, [end, 2.0 * end]]),
        )

    def past(self, times: int) -> Tuple[np.ndarray, np.ndarray]:
        """What each, integrated so many ``times`` from 0, comes to at its
        end, and the rate at which it goes on from there."""
        none = np.zeros(len(self.end))
        if times < 0:
            return none, none
        return (self.last, none) if times == 0 else (self.total, self.last)


def _with_its_rates(value: Any, many: int = 1) -> Any:
    """``value`` (scipy's ``PPoly``), the rate at which it changes, and so on
    (``many`` times), as one with a column for each: a time's piece is then
    looked for once."""
    from scipy.interpolate import PPoly

    rates = [value.derivative(n).c for n in range(many + 1)]
    rates = [np.pad(c, ((n, 0), (0, 0))) for n, c in enumerate(rates)]
    return PPoly(np.stack(rates, axis=2), value.x)


class Late:
    """What follows from starts that are late by a time that varies, as
    ``table``, one function, has it from each. Each of ``laws``, one after
    another, says how late the starts are: some ``Law`` together.

    How likely a start is goes on evenly from each of a law's times to the
    next, so the sum is of the function integrated twice, as it changes how
    fast it does, and once, as it jumps (but between two times all but as one,
    beside the time since anything can follow from the first start: for that
    each law is kept at some levels, each for times ``_SOONER`` times shorter
    than the one before)."""

    def __init__(self, table: Tables, laws: list):
        self.table = table
        value = table.alone()
        self._of = _with_its_rates(value)
        self._integral = _with_its_rates(value.antiderivative(2), 2)
        each = [self._weighed(law) for law in laws]
        levels = [self._levels(law) for law in laws]
        #: Where each last changes, where it may jump (as the first starts),
        #: and that and where it bends most, around the mean start.
        self.end = np.array([one[0] for one in each])
        self.jumps, self.bends = (
            self._even([one[k] for one in each]) for k in (1, 2)
        )
        #: When anything can first follow by each, its levels, and which its
        #: first is.
        self._start = np.array([min(one[0][0] for one in law) for law in laws])
        self._start += table.begins[0]
        self._count = np.array([len(one) for one in levels])
        self._level = np.cumsum(self._count) - self._count
        self._edges, self._steps, self._bends, self._once, self._chance = (
            self._even([kept[k] for one in levels for kept in one])
            for k in range(5)
        )

    def _weighed(self, law: List[Law]) -> tuple:
        """When what follows by one of the laws last changes, where it may
        jump, and that and where it bends most."""
        table = self.table
        end = table.end[0] + max(late[-1] for late, _, _ in law)
        starts, around = [[end]], []
        for late, chances, _ in law:
            width = np.diff(late)
            middle = 0.5 * (late[:-1] + late[1:])
            total = float(chances.sum())
            mean = float(chances @ middle) / total
            off = (middle - mean) ** 2 + width**2 / 12.0
            spread = np.sqrt(float(chances @ off) / total)
            starts.append(table.bends[0] + late[0])
            off = np.add.outer(table.bends[0] + mean, spread * _AROUND)
            around.append(off.ravel())
            wide = width > _AS_ONE * table.end[0]
            # (One that is cut short, as those put in before a time are, bends
            # what follows as it ends too.)
            last = np.abs((chances[wide] / width[wide])[-1:])
            if np.any(last * (late[-1] - late[0]) > _CLOSE * np.abs(total)):
                starts.append(table.bends[0] + late[-1])
        jumps = np.minimum(np.concatenate(starts), end)
        bends = np.clip(np.concatenate([jumps, *around]), 0.0, end)
        return end, jumps, bends

    def _levels(self, law: List[Law]) -> list:
        """What is kept of one of the laws for any time (see ``_kept``), and
        for those ever sooner after anything can follow from its first start,
        until none that do by then are as one, or as likely."""
        first = min(late[0] for late, _, _ in law)
        until = self.table.end[0]
        levels = [self._kept(law, until)]
        # (Those at one time are, however soon; and no two are told apart by
        # less than the last digits of the times themselves.)
        least = np.spacing(first + self.table.begins[0])
        while _AS_ONE * until > least and any(
            np.any((width > 0.0) & (width <= _AS_LIKELY * until))
            for width in (np.diff(late) for late, _, _ in law)
        ):
            until /= _SOONER
            begun = [np.count_nonzero(one[0] < first + until) for one in law]
            law = [
                (late[: n + 1], chances[:n], tilts[:n])
                for n, (late, chances, tilts) in zip(begun, law)
                if n
            ]
            levels.append(self._kept(law, until))
        return levels

    @staticmethod
    def _kept(law: List[Law], until: float) -> tuple:
        """Of the starts of one of the laws, for times up to ``until``: when
        their density jumps or bends, by how much it does, and how much faster
        it goes on, and, of those as one, when they are and their chance."""
        as_one, kept = _AS_ONE * until, []
        for late, chances, tilts in law:
            width = np.diff(late)
            middle = 0.5 * (late[:-1] + late[1:])
            wide = width > as_one
            density, tilt = np.zeros((2, len(width) + 2))
            density[1:-1][wide] = chances[wide] / width[wide]
            some = width > _AS_LIKELY * until
            tilt[1:-1][some] = tilts[some] * density[1:-1][some]
            jumps = np.diff(density) - (tilt[1:] + tilt[:-1])
            tilt[1:-1][some] *= 2.0 / width[some]
            bends = np.diff(tilt)
            changes = (jumps != 0.0) | (bends != 0.0)
            # (Of the others, those that are as one together are taken so: but
            # those less likely than none apart, as with the rest they may
            # come to none at all, which has no mean time.)
            narrow = ~wide & (chances != 0.0)
            middle, share = middle[narrow], chances[narrow]
            which = np.floor(middle / as_one) + 1j * (share < 0.0)
            _, one = np.unique(which, return_inverse=True)
            chance = np.bincount(one, share)
            once = np.bincount(one, share * middle) / chance
            kept.append(
                (late[changes], jumps[changes], bends[changes], once, chance)
            )
        return tuple(map(np.concatenate, zip(*kept)))

    @staticmethod
    def _even(rows: List[np.ndarray]) -> np.ndarray:
        """``rows`` as one array, with none (0) after the shorter ones."""
        out = np.zeros((len(rows), max(len(row) for row in rows)))
        for row, values in zip(out, rows):
            row[: len(values)] = values
        return out

    def read(self, k: np.ndarray, y: np.ndarray) -> np.ndarray:
        """What follows by the ``k``-th law at each time ``y``: it, the rate
        at which it changes, and the size of what it is the sum of."""
        out = np.zeros((3, len(y)))
        since = np.maximum(y - self._start[k], np.finfo(float).tiny)
        level = np.log(self.table.end[0]) - np.log(since)
        level = np.clip(level // np.log(_SOONER), 0, self._count[k] - 1)
        level = self._level[k] + level.astype(int)
        for start in range(0, len(y), _AT_ONCE):
            at = slice(start, start + _AT_ONCE)
            row = level[at]
            since = y[at, None] - self._edges[row]
            twice, once, of = np.moveaxis(self._integral(since), 2, 0)
            jumps, bends = self._steps[row], self._bends[row]
            sums = [(jumps * once, jumps * of), (bends * twice, bends * once)]
            since, chance = y[at, None] - self._once[row], self._chance[row]
            sums.append(tuple(chance * np.moveaxis(self._of(since), 2, 0)))
            for value, rate in sums:
                out[0, at] += value.sum(axis=1)
                out[1, at] += rate.sum(axis=1)
                out[2, at] += np.abs(value).sum(axis=1)
        return out

    def tables(self, least: np.ndarray, within: float = _CLOSE) -> Tables:
        """It, read: on cells from each time it may jump at to the next, ever
        smaller towards them (down to ``least``, of each), and then halved
        until the cubic by a cell's ends (their values and slopes) is what it
        is halfway, to this part of it (``within``), and rises as fast there,
        and all along it to ``_RATE`` of how fast it does, or what is off is
        next to never, or two times so near are one: what follows from one
        start may turn far sooner than the starts are spread."""
        from ._point_availability import _NEVER

        end = self.end
        # The cells' ends, by the gap (of ``k``, from ``low`` to ``high``)
        # they are in: read a hair within it, and taken from there to its end.
        edges = np.column_stack([np.zeros(len(end)), self.jumps, end])
        edges.sort(axis=1)
        as_one, hair = 1e-12 * end, 1e-13 * end
        least = np.maximum(least, as_one)
        k, j = np.nonzero(np.diff(edges) > as_one[:, None])
        low, high = edges[k, j], edges[k, j + 1]
        gap = np.arange(len(k))
        nearer = np.outer(high - low, _CLOSER)
        there, much = np.nonzero(nearer > least[k, None])
        nearer = nearer[there, much]
        times = np.concatenate(
            [low, high, low[there] + nearer, high[there] - nearer]
        )
        gap = np.concatenate([gap, gap, there, there])
        order = np.lexsort((times, gap))
        gap, times = gap[order], times[order]
        inside = np.clip(
            times, low[gap] + hair[k[gap]], high[gap] - hair[k[gap]]
        )
        v, s, _ = self.read(k[gap], inside)
        v += s * (times - inside)
        # (Just as the first start is, it does not rise yet, if it is to as a
        # power of the time since that is over 1.)
        first = np.flatnonzero(times == self._start[k[gap]])
        of = k[gap[first]]
        _, sooner, _ = self.read(of, self._start[of] + 0.5 * hair[of])
        rises = np.abs(s[first]) > (1.0 + _AT_A_RATE) * np.abs(sooner)
        s[first[rises]] = 0.0
        n = np.flatnonzero(gap[1:] == gap[:-1])
        k = k[gap[n]]
        cells = np.array(
            [times[n], times[n + 1], v[n], s[n], v[n + 1], s[n + 1]]
        )
        done: list = []
        while len(k):
            left, right, v0, s0, v1, s1 = cells
            width = right - left
            middle = left + 0.5 * width
            v, s, size = self.read(k, middle)
            rise = (v1 - v0) / width
            ends = _no_steeper(s0, rise), _no_steeper(s1, rise)
            digits = _LAST_DIGITS * size
            told = digits + _NEVER
            read = 0.5 * (v0 + v1) + 0.125 * width * (ends[0] - ends[1])
            # (A cubic is off by the fourth power of its cell: each half, kept,
            # by a 16th. But not one of other slopes than its own.)
            own = (ends[0] == s0) & (ends[1] == s1)
            close = np.where(own, 16.0, 1.0) * within * np.abs(v) + told
            # (Its slope there too: a function may cross the cubic halfway.)
            slope = 1.5 * rise - 0.25 * (ends[0] + ends[1])
            off = np.maximum(
                np.abs(read - v), 0.125 * width * np.abs(slope - s)
            )
            more = off > close
            # (A cubic so far off halfway rises by up to three times that over
            # its cell too fast or too slowly elsewhere, and its halves by an
            # eighth of it.)
            fast = np.max(np.abs([s0, s, s1]), axis=0)
            even = 8.0 / 3.0 * _RATE * width * fast + told
            more |= np.abs(read - v) > even
            # (One that turns within a cell may be the cubic halfway by
            # chance, but does not rise there as it does.)
            more |= width * np.abs(slope - s) > even
            # (Nor may what a half's slopes are held to, where it turns.)
            half = 0.5 * width
            for v_0, s_0, v_1, s_1 in ((v0, s0, v, s), (v, s, v1, s1)):
                rise = (v_1 - v_0) / half
                off = np.abs(_no_steeper(s_0, rise) - s_0)
                off += np.abs(_no_steeper(s_1, rise) - s_1)
                more |= 0.125 * half * off > close
            more &= width > 2.0 * as_one[k]
            first = np.array([left, middle, v0, s0, v, s])
            second = np.array([middle, right, v, s, v1, s1])
            done += [
                (k[~more], first[:, ~more], digits[~more]),
                (k[~more], second[:, ~more], digits[~more]),
            ]
            cells = np.concatenate([first[:, more], second[:, more]], axis=1)
            k = np.tile(k[more], 2)
        k, cells, digits = (np.concatenate(each, -1) for each in zip(*done))
        order = np.lexsort((cells[0], k))
        k, digits = k[order], digits[order]
        left, right, v0, s0, v1, s1 = cells[:, order]
        width = right - left
        # (So narrow that its values' last digits are all that they differ
        # from it by, a cell rises as its slopes say.)
        evenly = v0 + width * 0.5 * (s0 + s1)
        v1 = np.where(np.abs(v1 - evenly) <= digits, evenly, v1)
        rise = (v1 - v0) / width
        s0, s1 = _no_steeper(s0, rise), _no_steeper(s1, rise)
        cubic = _cubics(width, v0, s0, v1, s1)
        return Tables(k, left, cubic, end, self.bends, self.jumps)


def apart(times: np.ndarray, end: float) -> np.ndarray:
    """The different ones of ``times`` up to ``end``, in order, and it."""
    times = np.unique(np.append(times[times < end], end))
    return times[np.append(True, np.diff(times) > 1e-12 * end)]


def sampled(
    function: Callable,
    edges: np.ndarray,
    least: float,
    size: float,
    whole: float = np.inf,
    within: float = _CLOSE,
    soonest: float = np.inf,
    failed: Optional[Callable] = None,
    again: bool = False,
    turns: np.ndarray = np.empty(0),
) -> list:
    """The pieces of the ``Tables`` of ``function``, which is smooth between
    each of ``edges`` and the next, and made of values of up to ``size``: at
    times ever closer to them, at those at which its rate ``turns``, and then
    at the thirds of what is between any two of those that the cubic does not
    follow it between (``within`` this part of it), unless that is ``least``
    or less, or all but the times' own rounding. Of a share of a ``whole``,
    what is left of it is followed as closely; one that is known sooner after
    the first edge than ``least`` (or, ``again``, after each of them), from
    the ``soonest`` time after it on, two times to every doubling; and one
    worked out from the chance that a unit has ``failed`` by each time, no
    closer than the last digits of that."""

    def wide(times: np.ndarray) -> np.ndarray:
        return np.diff(times) > np.maximum(least, 1e-14 * times[1:])

    pieces = []
    for start, stop in zip(edges[:-1], edges[1:]):
        width, before = stop - start, np.nextafter(stop, 0.0)
        count = int(np.ceil(np.log2(max(width / least, 2.0))))
        near = width * 0.5 ** np.arange(1, count + 1)
        times = np.concatenate([[start, stop], start + near, stop - near[1:]])
        # (But no sooner than is told from the edge.)
        first = max(soonest, 1e-14 * start)
        if (again or start == edges[0]) and first < least:
            count = int(np.ceil(2.0 * np.log2(least / first)))
            sooner = least * 0.5 ** (0.5 * np.arange(1, count + 1))
            times = np.append(times, start + sooner[sooner < width])
        inside = turns[(turns > start) & (turns < stop)]
        times = np.unique(np.append(times, inside))
        values = function(np.minimum(times, before))
        cut = wide(times)
        while cut.any():
            at = np.flatnonzero(cut)
            thirds = np.outer(np.diff(times)[at], [1.0 / 3.0, 2.0 / 3.0])
            thirds += times[at, None]
            found = function(thirds.ravel())
            read = _pchip(times, values)(thirds.ravel())
            close = np.minimum(np.abs(found), np.abs(whole - found))
            close = within * close + _LAST_DIGITS * size
            if failed is not None:
                close += _LAST_FAILED * failed(thirds.ravel())
            after = np.repeat(at + 1, 2)
            times = np.insert(times, after, thirds.ravel())
            values = np.insert(values, after, found)
            parts = 1 + 2 * cut
            far = np.abs(read - found) > close
            cut[at] = far.reshape(-1, 2).any(axis=1)
            cut = np.repeat(cut, parts) & wide(times)
        pieces.append((times, values))
    return pieces


class Following:
    """What follows from many starts, summed. Each of ``groups`` is of so
    many (``numbers``) that start at each of some ``times``, in order, each
    worth what one of some ``Tables`` (``which`` of them) says from then on,
    and nothing before."""

    def __init__(
        self, groups: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Tables]]
    ):
        self.groups = groups

    def _summed(self, x: np.ndarray, times: int, side="right") -> np.ndarray:
        """The sum over the starts up to each ``x`` (before it, for a ``side``
        of ``"left"``) of what follows from each by then, integrated so many
        ``times`` (see ``Tables.read``). (Of a rate, a time a rounding before
        one of them begins, or may jump, is at it.)"""
        order = np.argsort(x, kind="stable")
        ordered = x[order]
        soon = just_after(ordered) if times < 0 else ordered
        out = np.zeros(len(x))
        for starts, numbers, which, tables in self.groups:
            ends = starts + tables.end[which]
            begun = np.searchsorted(starts, soon, side=side)
            over = np.searchsorted(
                np.maximum.accumulate(ends), ordered, side="right"
            )
            over = np.minimum(over, begun)
            for later in range(int((begun - over).max(initial=0))):
                on = np.flatnonzero(over + later < begun)
                start = over[on] + later
                k, y = which[start], ordered[on] - starts[start]
                if times < 0:
                    first = tables.begins[k]
                    since = since_dates(ordered[on], starts[start] + first)
                    y = tables.onto(k, y, soon[on] - starts[start])
                    y = np.where(since == 0.0, first, y)
                out[on] += numbers[start] * tables.read(k, y, times)
            # Those past their ends: what they come to there, and since.
            level, rate = (
                numbers * each[which] for each in tables.past(times)
            )
            level = np.append(0.0, np.cumsum(level - rate * ends))
            out += (
                level[over] + np.append(0.0, np.cumsum(rate))[over] * ordered
            )
        summed = np.empty(len(x))
        summed[order] = out
        return summed

    def at(self, x: np.ndarray) -> np.ndarray:
        """The sum at each time ``x``, of the starts up to it."""
        return self._summed(x, 0)

    def before(self, x: np.ndarray) -> np.ndarray:
        """The sum at each time ``x``, of the starts before it."""
        return self._summed(x, 0, side="left")

    def integral(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``at`` from 0 to each ``x``."""
        return self._summed(x, 1)

    def rate(self, x: np.ndarray) -> np.ndarray:
        """The rate at which ``at`` changes at each ``x``."""
        return self._summed(x, -1)

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times in ``[start, stop]`` between which it is smooth."""
        return self._from_each(start, stop, lambda tables: tables.bends)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which it may jump."""
        return self._from_each(start, stop, lambda tables: tables.jumps)

    def _from_each(
        self, start: float, stop: float, after: Callable
    ) -> np.ndarray:
        """The times in ``[start, stop]`` that are one of ``after(tables)``
        after a start."""
        parts = [np.empty(0)]
        for times, _, which, tables in self.groups:
            first = np.searchsorted(times, start - tables.end.max())
            last = np.searchsorted(times, stop, side="right")
            on = slice(first, last)
            each = times[on, None] + after(tables)[which[on]]
            parts.append(each.ravel())
        out = np.concatenate(parts)
        return out[(out >= start) & (out <= stop)]


class Own(NamedTuple):
    """A unit from when it is put in to when it is back from its first
    failure's repair or, unless it fails, comes to its age: by the time since,
    the chance that it is in that repair, that it is back from it (having had
    time to fail), and that it has failed."""

    repairing: Tables
    back: Tables
    failed: Tables


class Counted(NamedTuple):
    """The events of the units on schedule: how many of those back from a
    repair have started the maintenance at their age (``begun``); and the
    ``failures`` of those put in after 0."""

    begun: Following
    failures: Following


class OnSchedule(NamedTuple):
    """What follows from the units on schedule (see this module): the
    ``repairs`` of the first failure of each; how many of those back from one
    are in the maintenance at their age (``under_way``), and how many wait
    after it for one that is not dead on arrival (``waiting``); and their
    events (``counted``, as close as ``summed`` has them ``within``), worked
    out when they are first asked for. And what they are worked out from: the
    ``unit`` put in and the ``first``, up at 0 (if one is), or neither (see
    ``_partial_maintenance``); and when the units
    after the one failure there has been are put in (``returns``, as
    ``summed`` takes them), but for those after the last maintenance that is
    followed."""

    repairs: Following
    under_way: Following
    waiting: Following
    counted: Callable[..., Counted]
    unit: Optional[Own]
    first: Optional[Own]
    returns: list


def resolved(chain: Any, step: float) -> int:
    """How many maintenances of ``chain`` (a ``ChainDips``), the first aside,
    spread the times of those after them so far that a grid of ``step``
    follows what starts then (see ``_RESOLVED``): all it has, if none do."""
    for n in range(1, chain.count + 1):
        exact, late, chances, _ = chain.maintained(n).begins.parts()
        by = np.append(0.0, np.cumsum(chances))
        within = np.max(np.interp(late + _RESOLVED * step, late, by) - by)
        if max(exact / _CLOSE, _RESOLVED * within) <= 1.0:
            return n
    return chain.count


def parted(
    sf: Callable, splits, age: float, end: float
) -> Tuple[Tuple[Callable, Any], Optional[Tuple[Callable, Any]]]:
    """A down time in two, each a survival function and the times it changes
    quickly at: ``sf`` (quantiles ``splits``) brought smoothly to 0 from
    ``age`` to twice it, and the rest (None, where all but none last less
    than ``age``, or where none is over by ``end``, the last time asked for:
    no unit is then back, and nothing changes once it is down)."""
    from ._point_availability import _NEVER

    q = np.asarray(splits, dtype=float)
    q = q[np.isfinite(q) & (q > 0.0)]
    if float(np.asarray(sf(np.array([age])))[0]) <= _NEVER:
        return (sf, q), None
    if float(np.asarray(sf(np.array([end])))[0]) >= 1.0:
        return (sf, np.empty(0)), None

    def left_out(s):
        u = np.clip(np.asarray(s, dtype=float) / age - 1.0, 0.0, 1.0)
        return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)

    ages = np.linspace(age, 2.0 * age, 17)
    return (
        lambda s: (1.0 - left_out(s)) * sf(s),
        np.union1d(q[q < 2.0 * age], ages),
    ), (lambda s: left_out(s) * sf(s), np.union1d(q[q > age], ages))


def own(
    cdf: Callable,
    splits,
    pdf: Optional[Callable],
    due: float,
    repair: tuple,
    step: float,
    end: float,
    known: Optional[Own] = None,
) -> Own:
    """The ``Own`` of a unit of life ``cdf`` (quantiles ``splits``, and density
    ``pdf``, if that is known) that comes to its age at ``due``, and of
    ``repair`` (its survival function and quantiles), to ``end`` at most: from
    ``unit_curve`` alone, on a grid of ``step`` or less and its early grids,
    from when it can first fail. Or what is ``known`` of such a unit already,
    if that goes as far."""
    from ._point_availability import (
        _EARLY_CHANCE,
        _NEXT_TO_NONE,
        First,
        _atoms,
        _capped,
        _ended,
        _guaranteed,
        on_grid,
        repair_scale,
        unit_curve,
    )

    sf, sf_splits = repair
    begin = _guaranteed(cdf, splits, np.linspace(0.0, due, 1025), due)
    life = First(cdf, splits, pdf=pdf).after(begin)
    assert life.cdf is not None
    due = due - begin
    last = due + min(float(np.max(sf_splits, initial=0.0)), end)
    if known is not None and known.failed.end[0] >= begin + last:
        return known
    # ``due`` is on the grid's points or, within its first steps, on those of
    # the early grids that are fine enough beside it.
    steps = float(np.ceil(due / step - 1e-9))
    if steps < _STEPS:
        finer = np.floor(np.log(_STEPS * step / due) / np.log(4.0) + 1e-9)
        steps = _STEPS / 4.0**finer
    # (And a fixed repair time too, if they can be.)
    fine = on_grid(due / steps, due, repair_scale(sf, sf_splits).fixed)
    curve = unit_curve(
        life.cdf,
        life.splits,
        sf,
        sf_splits,
        fine,
        int(np.ceil(last / fine)) + 2,
        age=due,
        alone=True,
    )
    failed = _capped(life.cdf, due, float(life.cdf(np.array([due]))[0]))
    # It may jump or bend where failures start or stop, or happen at an
    # exact time, and an exact repair time after that.
    starts = np.array([0.0, due, *(at for _, at, _, _ in curve.dips)])
    exact = _atoms(_ended(sf), sf_splits, last)
    after = np.add.outer(starts, [time for time, _ in exact]).ravel()
    edges = apart(np.concatenate([starts, after]), last)
    finest = curve
    while finest.early is not None:
        finest = finest.early
    # (What has failed is known within a step too, however soon: the tables
    # begin where next to none has, or as many have by half the time as half
    # and next to none of their repairs is over, or a time is no longer told
    # from ``begin``, or from 0.)
    told = 1e-14 * begin
    soonest = least = max(float(finest.times[1]) / _SOONEST, told)
    while soonest > max(10.0 * told, _FAR_SOONER * least):
        none, by_half, by = failed(soonest * np.array([0.0, 0.5, 1.0]))
        uneven = abs(2.0 * (by_half - none) - (by - none))
        lasting, left = np.asarray(sf(np.array([0.0, soonest])), dtype=float)
        uneven += (lasting - left) * (by - none)
        if by - none <= _EARLY_CHANCE or uneven <= _CLOSE * (by - none):
            break
        soonest = max(soonest / _SOONEST, told)

    # (How fast they change is not known of a life that may end at exact times,
    # or of one with no density.)
    changing = not _atoms(cdf, splits, due + begin)
    dense = changing and pdf is not None
    # Where every repair takes one of some exact times, or none, those back
    # are the ones that failed so long before, whatever the grid. (``_atoms``
    # leaves out the least likely of the times.)
    lasting, left = np.asarray(sf(np.array([0.0, last])), dtype=float)
    at_once = 1.0 - lasting
    others = lasting - left - sum(chance for _, chance in exact)
    known_back = dense and others <= 10.0 * _NEXT_TO_NONE

    def table(
        function: Callable, size: Callable, rate: Optional[Callable]
    ) -> Tables:
        largest = float(np.max(size(curve.times)))
        pieces: List[tuple] = []
        if begin > 0.0:
            pieces.append((np.array([0.0, begin]), np.zeros(2)))
        for times, values in sampled(
            function,
            edges,
            least,
            largest,
            soonest=soonest,
            failed=failed,
            again=known_back,
        ):
            piece: tuple = (begin + times, values)
            if rate is not None:
                # (Before the last, where it may jump, by more than what is
                # taken to be at it.)
                until = times[-1] * (1.0 - 2.0**-40)
                piece += (rate(np.minimum(times, until)),)
            pieces.append(piece)
        return Tables.of(pieces)

    def failing(y: np.ndarray) -> np.ndarray:
        assert life.pdf is not None
        return np.where(y < due, life.pdf(y), 0.0)

    def falling(y: np.ndarray) -> np.ndarray:
        return -curve.derivative(y, fine)

    def repaired(y: np.ndarray) -> np.ndarray:
        # (Not known as the first may fail, where both are without end.)
        with np.errstate(invalid="ignore"):
            return failing(y) - falling(y)

    def returned(of: Callable) -> Callable:
        """``of`` those that failed, what it is of those back by then."""

        def back(y: np.ndarray) -> np.ndarray:
            out = at_once * of(y)
            for time, chance in exact:
                on = y >= time
                out[on] += chance * of(y[on] - time)
            return out

        return back

    if known_back:
        back, returning = returned(failed), returned(failing)
        return Own(
            table(
                lambda y: failed(y) - back(y),
                curve.down_at,
                lambda y: failing(y) - returning(y),
            ),
            table(back, failed, returning),
            table(failed, failed, failing),
        )
    return Own(
        table(curve.down_at, curve.down_at, falling if changing else None),
        table(
            lambda y: failed(y) - curve.down_at(y),
            failed,
            repaired if dense else None,
        ),
        table(failed, failed, failing if dense else None),
    )


def from_start(span: Any, number: float, table: Tables) -> tuple:
    """``number`` times ``table`` from when ``span`` begins (see
    ``summed``)."""
    times = ((span.begins, 1.0),)
    return span.due, times, span.later, number * span.numbers, table


def from_0(table: Tables) -> tuple:
    """``table`` from 0 (see ``summed``)."""
    from ._point_availability import _Sum

    return 0.0, ((_Sum(0.0), 1.0),), np.zeros(1), np.ones(1), table


def summed(
    starts: list,
    end: float,
    since: float = -np.inf,
    within: float = _CLOSE,
) -> Following:
    """The sum up to ``end`` of a function (``Tables`` of one) from each of
    ``starts`` (but those known to be at ``since`` or before): ``(due, sums,
    later, numbers, table)``, so many ``later`` than ``due`` by each of some
    times, and by a time that varies as ``sums`` say, ``(_Sum, 1.0)`` for its
    distribution, or one's less another's, ``(_Sum, -1.0)``; what follows from
    those is known to this part of it (``within``)."""
    exact: dict = {}
    spread: dict = {}
    for due, sums, later, numbers, table in starts:
        if due + sums[0][0].least > end:
            continue
        known, laws = [], []
        soonest = np.inf
        for times, sign in sums:
            atom, late, chances, tilts = times.parts()
            if atom:
                known.append((times.least, sign * atom))
            if len(chances):
                laws.append((times.least + late, sign * chances, tilts))
                # (Later on there is more, beside which it is not.)
                width = np.diff(late)
                after = float(np.median(width))
                if due == 0.0:
                    first = width[(np.cumsum(chances) > _FIRST) & (width > 0)]
                    # (None, where next to none has started by the end.)
                    after = min([after, *first[:1]])
                soonest = min(soonest, after)
        if laws and len(sums) > 1:
            # (What one sum leaves of another is a function of its own,
            # so that a small one keeps its digits.)
            for least, atom in known:
                laws.append((np.full(2, least), np.array([atom]), np.zeros(1)))
            known = []
        for least, atom in known:
            each = exact.setdefault(id(table), (table, []))[1]
            each.append(np.array([due + (least + later), numbers * atom]))
        if laws:
            each = spread.setdefault(id(table), (table, []))[1]
            each.append((due + later, numbers, laws, soonest))
    groups = []
    for table, each in exact.values():
        times, numbers = np.concatenate(each, axis=1)
        order = np.argsort(times, kind="stable")
        order = order[times[order] > since]
        if len(order):
            same = np.zeros(len(order), dtype=int)
            groups.append((times[order], numbers[order], same, table))
    for table, each in spread.values():
        times = np.concatenate([one[0] for one in each])
        numbers = np.concatenate([one[1] for one in each])
        which = np.repeat(np.arange(len(each)), [len(one[0]) for one in each])
        order = np.argsort(times, kind="stable")
        late = Late(table, [one[2] for one in each])
        least = np.array([one[3] for one in each])
        tables = late.tables(least, within)
        groups.append((times[order], numbers[order], which[order], tables))
    return Following(groups)


def on_schedule(
    chain: Any,
    follow: int,
    link: float,
    first: Optional[Life],
    new: Life,
    repair: Tuple[Callable, Any],
    step: float,
    end: float,
    later: Optional[Own] = None,
) -> OnSchedule:
    """What follows from the units on schedule up to ``end``, those that
    ``chain`` (a ``ChainDips``) has the maintenance of, each reaching its age
    after another with probability ``link``: the first, and the ``follow``
    after it.

    ``first`` is the life of the unit up at 0 (its CDF, quantiles and density;
    None for one put in at 0 or later, which is then like those put in after a
    maintenance), and ``new`` theirs. ``repair`` is the time of their
    repairs, and ``step`` the grid's. ``later`` is what follows from one of
    them, where that is known (see ``own``).

    A unit back from the one failure there has been since 0 comes to its age
    as the units on schedule do that have had as many maintenances before
    them, but later by the time from when the one that failed was put in to
    when it was back. That one may have been any of them (but for the first
    unit, if it was up at 0, whose failure is followed by itself)."""
    unit = own(*new, min(chain.age, end), repair, step, end, later)
    # (Those put in after the last maintenance followed are the grid's.)
    last = follow if follow < chain.count else follow + 1
    after = [chain.put_in_after(n) for n in range(0 if first else -1, last)]
    failures = [from_start(span, span.chance, unit.failed) for span in after]
    repairs = [from_start(span, span.chance, unit.repairing) for span in after]
    # Those back from a failure, and how many of them come to their age as the
    # n-th on schedule does (that failure being any one's before it).
    each = [
        (chain.maintained(n), chain.dead_after(n), chain.put_in_after(n))
        for n in range(follow + 1)
    ]
    back = [
        (*spans, spans[0].chance * (n + (first is None)), unit.back)
        for n, spans in enumerate(each)
    ]
    one = None
    returns = [from_start(span, span.chance, unit.back) for span in after]
    if first is not None and chain.first_due > 0.0:
        due = min(chain.first_due, end)
        one = own(*first, due, repair, step, end)
        repairs.append(from_0(one.repairing))
        returns.append(from_0(one.back))
        for n, spans in enumerate(each):
            due = (n + 1) * chain.age
            then = (span and span._replace(due=due) for span in spans)
            back.append((*then, link ** (n + 1), one.back))
    maintained, dead_ones, put_in = [], [], []
    for span, dead, live, number, table in back:
        put_in.append(from_start(live, number, table))
        start = from_start(span, number, table)
        maintained.append(
            (start[0], (*start[1], (span.ends, -1.0)), *start[2:])
        )
        if dead is None:
            continue
        start = from_start(dead, number, table)
        if dead.begins is not dead.ends:
            start = start[0], (*start[1], (dead.ends, -1.0)), *start[2:]
        else:
            # In a repair of a fixed time: less those from its end on.
            over = start[0], start[1], dead.until, -start[3], table
            dead_ones.append(over)
        dead_ones.append(start)
    returns += [
        start for k, start in enumerate(put_in) if k % (follow + 1) < last
    ]
    under_way, waiting = summed(maintained, end), summed(dead_ones, end)

    @functools.cache
    def counted(within: float = _CLOSE) -> Counted:
        since = -np.inf if first else 0.0
        # (Those whose maintenance has begun are in it, or wait, or it has a
        # unit in that works. So what they are down for takes from them what
        # it adds, to the last digit, however fast they come.)
        now = summed(put_in, end, within=within)
        return Counted(
            Following(under_way.groups + waiting.groups + now.groups),
            summed(failures, end, since, within),
        )

    return OnSchedule(
        summed(repairs, end),
        under_way,
        waiting,
        counted,
        unit,
        one,
        returns,
    )
