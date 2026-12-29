"""Where the failures of a group go, for :mod:`._by_failures`: points where
the density is, given by shares of it."""

import functools
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np

if TYPE_CHECKING:
    from ._by_failures import Case

#: What stands for nothing, whose log is wanted.
NONE = 1e-300
#: The power of the density that the points are placed by: wider than it is,
#: as what must have happened by a time given is not where it is likely.
_WIDER = 0.3
#: What is added to the density, to its most, that the points are placed by.
_FLOOR = 1e-14
#: The lines at which the places are worked out, the points along each, and
#: how far these go (in the log of the odds of a part of the room).
_LINES, _ALONG, FAR = 48, 72, 30.0
#: The shares at which the places are kept: so many, evenly apart in the log
#: of the odds, to so far.
_SHARES, _ENDS = 257, 28.0
#: A share so small that where it ends is not known.
_NIL = 1e-9


class Points:
    """The points at which integrals are worked out, in each dimension of so
    many (Gauss's rule): more to a ``step``; or a few, for a ``rough``
    answer."""

    #: By how many dimensions there are, and by the step.
    _each = {
        1: (12, 20, 32, 50, 80, 128, 200),
        2: (10, 16, 24, 36, 54, 80, 120),
        3: (8, 12, 18, 26, 38, 54, 76),
        4: (6, 8, 11, 15, 20, 27),
        5: (5, 7, 9, 12, 15, 19),
    }
    #: The most dimensions.
    most = max(_each)

    def __init__(self, step: int, rough: bool = False):
        self._step, self._rough = step, rough

    @classmethod
    def steps(cls, count: int) -> range:
        """The steps after the first, in so many dimensions."""
        return range(1, len(cls._each.get(count, cls._each[1])))

    def of(self, count: int) -> Tuple[np.ndarray, np.ndarray]:
        """The points, from 0 to 1, and their weights."""
        if count == 0:
            return np.ones(1), np.ones(1)
        if self._rough:
            return _gauss(4 if count < 4 else 3)
        return _gauss(self._each[count][self._step])


@functools.lru_cache(maxsize=64)
def _gauss(many: int) -> Tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(many)
    return (1.0 + x) / 2.0, w / 2.0


_X5, _W5 = _gauss(5)


class Places:
    """Where the ``i``-th failure of a ``case`` goes between its earliest and
    its latest, given when the next one comes: by shares of its density, on
    lines of the latter."""

    def __init__(self, case: "Case", i: int):
        begin, times = case.earliest[i + 1], case.group.times
        since = np.unique(np.append(times[times > begin] - begin, times))
        logs = np.log(since[since > 0.0])
        along = np.linspace(0.0, 1.0, len(logs))
        along = 0.6 * along + 0.4 * (logs - logs[0]) / (logs[-1] - logs[0])
        self._begin = begin
        self._lines = np.interp(np.linspace(0.0, 1.0, _LINES), along, logs)
        #: The places of given shares, by how many there are.
        self._kept: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        when = begin + np.exp(self._lines)
        room, leasts = case.room(i, when, [])
        # (How long after its earliest the next comes, a time does not tell.)
        known = case.since_first(i + 1, np.exp(self._lines))
        y = np.tile(np.linspace(-FAR, FAR, _ALONG), (_LINES, 1))
        to = np.repeat(np.arange(_LINES), _ALONG)
        # The points along a line move to where the density is, twice.
        for again in (True, True, False):
            after, gap, rate = room.at(to, y.ravel())
            dense = rate * case.over(
                room.low + after,
                i,
                [room.least[to] + gap],
                Points(0, True),
                "any",
                {
                    **{unit: ages[to] for unit, ages in known.items()},
                    **case.since(i, room, leasts, to, after, gap),
                },
            )
            dense = np.where(np.isfinite(dense), dense, 0.0).reshape(y.shape)
            most = dense.max(axis=1, keepdims=True)
            dense = dense / np.where(most > 0.0, most, 1.0) + _FLOOR
            logs = _WIDER * np.log(dense)
            if again:
                y = _spread(y, logs)
        self._y, self._logs = _drawn_on(y), _drawn_on(logs)
        self._apart = 2.0 * _ENDS / (_SHARES - 1)
        odds = np.linspace(-_ENDS, _ENDS, _SHARES)
        #: The places of the shares on each line (``_drawn_on`` both ways).
        self._places = _drawn_on(_drawn_on(self._at_lines(odds)).T).T

    def _near(self, when) -> Tuple[np.ndarray, List[np.ndarray]]:
        """The first of the four lines about each time, and their weights:
        between lines the places and their slopes are the same average of
        those of the lines about, so that the one is the other's slope."""
        log = np.log(np.maximum(when - self._begin, NONE))
        at = np.interp(log, self._lines, np.arange(_LINES))
        line = np.minimum(at.astype(int), _LINES - 2)
        return line, _blend(at - line)

    def _odds(self, share) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where a share is among those kept, and how fast that changes."""
        odds = np.log(share) - np.log1p(-share)
        at = (np.clip(odds, -_ENDS, _ENDS) + _ENDS) / self._apart
        cell = np.minimum(at.astype(int), _SHARES - 2)
        return cell, at - cell, 1.0 / (self._apart * share * (1.0 - share))

    def nodes(self, when, x) -> Tuple[np.ndarray, np.ndarray]:
        """The places of the shares ``x`` (``Points``' own), one after
        another, given when the next failure comes (each time ``len(x)``
        times over); and how fast each rises with the share."""
        if len(x) not in self._kept:
            cell, at, rate = self._odds(x)
            lines = np.arange(_LINES + 2)[:, None]
            self._kept[len(x)] = (
                _drawn(self._places, lines, cell, at),
                _slope(self._places, lines, cell, at) * rate,
            )
        line, weights = self._near(when[:: len(x)])
        places, slopes = (
            _summed(w[:, None] * rows[line + j] for j, w in enumerate(weights))
            for rows in self._kept[len(x)]
        )
        return places.ravel(), slopes.ravel()

    def at(self, when, share) -> Tuple[np.ndarray, np.ndarray]:
        """``nodes``, of any shares, one to a time."""
        cell, at, rate = self._odds(share)
        place, slope = self._read(*self._near(when), cell, at)
        return place, slope * rate

    def share(self, when, place) -> np.ndarray:
        """The share that goes before a ``place``, one to a time (none before
        no place, which is ``-inf``)."""
        out, some = np.zeros(len(when)), np.flatnonzero(np.isfinite(place))
        if not len(some):
            return out
        place, (line, weights) = place[some], self._near(when[some])
        # First from the lines about it, read off by themselves.
        away = 1e3 * np.arange(_LINES + 2)
        lines = (self._places[:, 1:-1] + away[:, None]).ravel()
        places = np.tile(np.arange(float(_SHARES)), _LINES + 2)
        at = _summed(
            w * np.interp(place + away[line + j], lines, places)
            for j, w in enumerate(weights)
        )
        low, high = np.zeros(len(some)), np.full(len(some), _SHARES - 1.0)
        for _ in range(60):
            cell = np.minimum(at.astype(int), _SHARES - 2)
            now, rate = self._read(line, weights, cell, at - cell)
            early = now < place
            low, high = np.where(early, at, low), np.where(early, high, at)
            new = at + (place - now) / rate
            inside = (new >= low) & (new <= high)
            new = np.where(inside, new, (low + high) / 2.0)
            moved, at = np.abs(new - at).max(), new
            if moved < 1e-5:
                break
        out[some] = np.where(at > 1e-5, expit(at * self._apart - _ENDS), 0.0)
        return out

    def _read(self, line, weights, cell, at) -> Tuple[np.ndarray, np.ndarray]:
        """The places so far into a ``cell`` of the shares that are kept, by
        the ``weights`` of four lines, and how fast they rise."""
        wide, flat = self._places.shape[1], self._places.ravel()
        first, to = line * wide + cell, 1.0 - at
        rises = [to * to / 2.0, 0.5 + at * to, at * at / 2.0]
        slopes = [
            -rises[0],
            rises[0] - rises[1],
            rises[1] - rises[2],
            rises[2],
        ]
        place, slope = np.zeros(len(at)), np.zeros(len(at))
        for i, (drawn, rise) in enumerate(zip(_blend(at), slopes)):
            row = _summed(
                w * flat.take(first + j * wide + i)
                for j, w in enumerate(weights)
            )
            place += drawn * row
            slope += rise * row
        return place, slope

    def _at_lines(self, odds) -> np.ndarray:
        """Where the shares of some (logs of) ``odds`` are on the lines."""
        lines = np.arange(_LINES)[:, None]
        cells = np.arange(_ALONG - 1)[None, :, None]
        dense = self._dense(lines[:, :, None], cells, _X5) @ _W5
        nil = np.zeros((_LINES, 1))
        # What is before each point, and after it, each added up by itself.
        before = np.hstack((nil, np.cumsum(dense, axis=1)))
        after = np.hstack((np.cumsum(dense[:, ::-1], axis=1)[:, ::-1], nil))
        want = before[:, -1:] * expit(odds)
        rest = before[:, -1:] * expit(-odds)
        cell = np.array(
            [
                np.where(
                    odds < 0.0,
                    np.searchsorted(b, w, side="right") - 1,
                    _ALONG - 1 - np.searchsorted(a[::-1], r, side="left"),
                )
                for a, b, w, r in zip(after, before, want, rest)
            ]
        )
        cell = np.clip(cell, 0, _ALONG - 2)
        left = np.where(
            odds < 0.0,
            want - np.take_along_axis(before, cell, axis=1),
            np.take_along_axis(after, cell, axis=1) - rest,
        )
        low, high = np.zeros(left.shape), np.ones(left.shape)
        at = np.clip(left / np.take_along_axis(dense, cell, axis=1), 0.0, 1.0)
        for _ in range(60):
            inner = self._dense(
                lines[:, :, None], cell[:, :, None], at[:, :, None] * _X5
            )
            off = inner @ _W5 * at - left
            low = np.where(off < 0.0, at, low)
            high = np.where(off < 0.0, high, at)
            new = at - off / self._dense(lines, cell, at)
            inside = (new >= low) & (new <= high)
            new = np.where(inside, new, (low + high) / 2.0)
            moved, at = np.abs(new - at).max(), new
            if moved < 1e-5:
                break
        return _drawn(self._y, lines, cell, at)

    def _dense(self, line, cell, at) -> np.ndarray:
        """The density on some of the lines, so far (``at``) into a cell, to
        a change of that."""
        return np.exp(_drawn(self._logs, line, cell, at)) * _slope(
            self._y, line, cell, at
        )


class Room:
    """Where a failure may be: from a time to so long (at ``least``) before
    the next, and the powers by which its places are drawn to either end, for
    a density that rises as a small power there to be even."""

    def __init__(self, low: float, when, least, to_low: float, to_high):
        self.low, self.least = low, least
        self.wide = np.maximum(when - least - low, 0.0)
        self._to_low, self.to_high = to_low, to_high

    def but(self, some, other: "Room") -> "Room":
        """This one, but ``some`` of its rows another's."""
        out = Room(self.low, self.low, self.least, self._to_low, None)
        out.least = np.where(some, other.least, self.least)
        out.wide = np.where(some, other.wide, self.wide)
        out.to_high = np.where(some, other.to_high, self.to_high)
        return out

    def _odds(self, place, to_high) -> Tuple[np.ndarray, np.ndarray]:
        """The log of the odds of the part of the room before a place, and
        how fast it changes with it."""
        up = np.logaddexp(0.0, -place)
        down = np.logaddexp(0.0, place)
        rate = self._to_low * np.exp(-down) + to_high * np.exp(-up)
        return to_high * down - self._to_low * up, rate

    def at(self, to, place) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How long after its earliest and before its latest it is at a
        ``place`` (in the ``to``-th of the rooms), and how fast that changes
        with the place."""
        odds, rate = self._odds(place, self.to_high[to])
        wide = self.wide[to]
        after, before = wide * expit(odds), wide * expit(-odds)
        return after, before, after * expit(-odds) * rate

    def place(self, part) -> np.ndarray:
        """The place that a ``part`` of the room is before."""
        inside = (part > 0.0) & (part < 1.0)
        part = np.where(inside, part, 0.5)
        want = np.log(part) - np.log1p(-part)
        low, high = np.full(len(part), -FAR), np.full(len(part), FAR)
        place = np.zeros(len(part))
        for _ in range(40):
            odds, rate = self._odds(place, self.to_high)
            low = np.where(odds < want, place, low)
            high = np.where(odds < want, high, place)
            new = place + (want - odds) / rate
            new = np.where((new > low) & (new < high), new, (low + high) / 2)
            moved, place = np.abs(new - place).max(), new
            if moved < 1e-9:
                break
        return np.where(inside, place, -np.inf)


class Within:
    """Points of a ``room``, by shares of the density that ``places`` were
    drawn for: that of a failure ``given`` only when the next comes, whose
    room may go on past this one's end. The shares are then of what comes
    before that end."""

    def __init__(self, places: Places, given: Room, when, room: Room):
        self._places, self._given = places, given
        self._when, self._room = when, room
        self._tight = room.wide < given.wide * (1.0 - 1e-12)
        self._tight &= room.wide > 0.0
        self._all = not self._tight.any()
        if not self._all:
            part = room.wide / np.maximum(given.wide, NONE)
            top = places.share(when, given.place(part))
            # (Of a room that ends before next to any of them, the points go
            # as they would were it the whole.)
            nil = self._tight & (top < _NIL)
            self._given, self._tight = given.but(nil, room), self._tight & ~nil
            self._top = np.where(self._tight, top, 1.0)
            self._power = np.where(self._tight, room.to_high, 1.0)

    def share(self, part) -> np.ndarray:
        """The share of the points before a ``part`` of the room."""
        given = self._given
        if self._all:
            return self._places.share(self._when, given.place(part))
        place = given.place(part * self._room.wide / given.wide)
        share = self._places.share(self._when, place) / self._top
        rest = np.maximum(1.0 - share, 0.0) ** (1.0 / self._power)
        return np.where(self._tight, 1.0 - rest, share)

    def nodes(self, to, x) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``at``, of the shares ``x`` (``Points``' own) in each room."""
        if not self._all:
            return self.at(to, np.tile(x, len(self._when)))
        place, slope = self._places.nodes(self._when[to], x)
        return self._from(to, place, slope)

    def at(self, to, share) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How long after its earliest and before its latest it is at a
        ``share`` (in the ``to``-th of the rooms), and how fast that changes
        with the share."""
        if self._all:
            return self._from(to, *self._places.at(self._when[to], share))
        # Drawn to the end by the power that the density rises by from there.
        top, rest = self._top[to], (1.0 - share) ** self._power[to]
        place, slope = self._places.at(self._when[to], top * (1.0 - rest))
        after, gap, rate = self._from(to, place, slope)
        tight, wide = self._tight[to], self._room.wide[to]
        # (Next to the end, how long before it, and not what is left.)
        left, short = wide - after, rate * top * rest
        left = np.where(left > 1e-7 * wide, left, short)
        rate *= top * self._power[to] * rest / (1.0 - share)
        return after, np.where(tight, left, gap), rate

    def _from(self, to, place, slope):
        after, gap, rate = self._given.at(to, place)
        return after, gap, np.where(self._room.wide[to] > 0.0, rate, 0) * slope


def expit(place) -> np.ndarray:
    """The part whose odds a ``place`` is the log of."""
    return 1.0 / (1.0 + np.exp(np.minimum(-place, 700.0)))


def _summed(rows) -> np.ndarray:
    """The sum of some arrays."""
    return functools.reduce(np.add, rows)


def _drawn_on(rows) -> np.ndarray:
    """Each of the ``rows`` with one more at either end, as far on."""
    first = 2.0 * rows[:, :1] - rows[:, 1:2]
    last = 2.0 * rows[:, -1:] - rows[:, -2:-1]
    return np.concatenate((first, rows, last), axis=1)


def _blend(at) -> List[np.ndarray]:
    """What each of the four points about it weighs, so far into a cell, that
    a smooth curve is drawn by (a cubic B-spline's: none below 0, and as one
    goes on they change without a kink)."""
    to = 1.0 - at
    return [
        to**3 / 6.0,
        (4.0 - 3.0 * at * at * (2.0 - at)) / 6.0,
        (4.0 - 3.0 * to * to * (2.0 - to)) / 6.0,
        at**3 / 6.0,
    ]


def _drawn(rows, line, cell, at) -> np.ndarray:
    """The curve drawn by the points of some of the ``rows`` (each with one
    more at either end), so far into a ``cell`` of it."""
    return _summed(w * rows[line, cell + j] for j, w in enumerate(_blend(at)))


def _slope(rows, line, cell, at) -> np.ndarray:
    """How fast that curve (``_drawn``) rises."""
    to = 1.0 - at
    weights = [to * to / 2.0, 0.5 + at * to, at * at / 2.0]
    return _summed(
        w * (rows[line, cell + j + 1] - rows[line, cell + j])
        for j, w in enumerate(weights)
    )


def _spread(y, logs) -> np.ndarray:
    """The points ``y`` along each line again, closer where there is much of
    the density, and where it turns."""
    wide, dense = np.diff(y, axis=1), np.exp(logs)
    area = (dense[:, 1:] + dense[:, :-1]) * wide
    turn = np.abs(np.diff(logs, axis=1))
    parts = 0.2 * wide / wide.sum(axis=1, keepdims=True)
    for part in (area, turn):
        whole = part.sum(axis=1, keepdims=True)
        parts += 0.4 * part / np.where(whole > 0.0, whole, 1.0)
    along: Any = np.cumsum(np.insert(parts, 0, 0.0, axis=1), axis=1)
    even = np.linspace(0.0, 1.0, y.shape[1])
    return np.array(
        [np.interp(even, a / a[-1], row) for a, row in zip(along, y)]
    )
