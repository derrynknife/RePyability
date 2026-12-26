"""Units replaced or tested on the same dates: their replacements in a lead
time in the long run, from a random time and before one of them.

A unit under block replacement every ``T`` is replaced as it fails, and on
each date ``T, 2T, ...`` that finds it up (``Block``); one whose failures are
hidden, at the test that finds it failed (``Tested``). The dates are the
calendar's, so a fleet's units have them in common, and the components of a
part that have one interval: they are replaced together, and between the dates
each goes its own way.

**Windows.** All of it is put together from windows of time at known places
between the dates: in one of them the units are independent, so what a fleet
uses is what one unit does, added up. A lead time from a random time is a
window that opens anywhere in the interval, evenly. The demands come of the
same windows. As a window's end moves on from ``b`` to ``c``, one demand finds
just ``k`` on order if no more than ``k`` were used up to ``b`` and more than
``k`` up to ``c``, and none does otherwise, however many come at one instant:
``P(N(a, b) <= k) - P(N(a, c) <= k)`` of them do. So on a date the first of a
fleet's demands finds the shelf as it was, and the last finds the others' on
order.

**Tested units** are replaced at the tests alone, so the windows are those of
the two whole numbers of tests that a lead time can hold, and the last test of
the longer one is the demand's.

**Block replacement** needs a unit's place in the interval, on a grid of ``m``
steps to it, the dates on its points. A lead time of ``k`` steps has a window
for each step of the interval: a time somewhere in the step has its lead time
end as far into the step ``k`` on, and is read as the mean of the two times at
the step's ends, just after the one and just before the other. So is a demand
that falls in a step, and a date's demands have a window of their own. A lead
time that is no whole number of steps is read from the nearest three on its
side of the whole intervals, where what a demand finds jumps, by the parabola
through them. The error falls as the square of the step (``_durations``).

A window that opens and ends within one interval has ``s`` failures or more if
one falls in a step of it and just ``s - 1`` more follow before its end
(``_within``). One with a date in it is followed over it:

- *Repairs and block replacements in no time* (``_in_no_time``): each interval
  starts with a new unit, so what the window uses is what is used up to its
  first date, in each whole interval and after its last date, added up, with
  the dates' own: one each, and one more for each unit put in there that is
  dead on arrival.
- *Repairs or block replacements that take time* (``_with_work``): a unit down
  on a date is not replaced on it, and what it does next depends on when it is
  back. Intervals are followed one after another until each is as the one
  before (``_settled``), which gives where a unit is at any place in the
  interval. From each, its replacements are followed one after another.
"""

import math
from typing import (
    Any,
    Callable,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd._durations import (
    LEAST,
    MAX_COUNT,
    TOO_MANY,
    Time,
    between,
    chances,
    fitting,
    in_steps,
    moved,
    refined,
)

#: The steps of the coarsest grid, to the shorter of the lead time and the
#: interval; the most of the finest, to the interval; the most cells of the
#: rows that work which takes time is followed in; and the most steps that a
#: unit new at 0 is followed for.
STEPS, MOST_STEPS, MOST_CELLS, MOST_NEW = 32, 2**15, 2**22, 2**17
#: What is left out of the chances added up: the demands are small differences
#: of many windows, whose rounding must be far below a chance worth giving.
_NONE = 1e-24
#: The longest work followed, in intervals, and the chance of longer that is
#: let go.
_LONGEST, _LONGER = 64, 1e-12


class Block(NamedTuple):
    """What a component under block replacement replaces on: its life, its
    repair time and its block replacement's duration (None for one in no
    time), its block interval, the ``component`` itself and its ``node``."""

    life: Time
    repair: Time
    maintenance: Optional[Time]
    interval: float
    component: Any
    node: Any


class Tested(NamedTuple):
    """What a component with hidden failures replaces on: its tests, at
    ``first`` and every ``interval`` after; ``found(n)``, the chances that
    the unit in service at 0 is found failed at each of the first ``n``
    tests; and ``cycle``, the chances that a unit renewed at a test is
    found failed ``1, 2, ...`` tests later. With tests that can miss a
    failure, ``cycle`` has a row for each place in the full tests' period
    of the test that renews the unit, and ``position`` is the first test's
    place."""

    first: float
    interval: float
    found: Callable[[int], np.ndarray]
    cycle: np.ndarray
    position: int = 0


#: A kind of unit's chances of 0, 1, 2, ... replacements (the last axis) in
#: some windows alike, and each one's share of the random times and of the
#: demands: what is used from a random time is the first added up, and as many
#: demands find up to ``k`` on order as the second has chances of up to ``k``.
_Windows = Iterable[Tuple[Tuple[float, float], List[np.ndarray]]]


def in_a_lead_time(
    models: Sequence[Any], fleet: int, lead: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    """``fleet`` units of each of ``models``, all ``Block`` or all ``Tested``,
    on the same dates: the chances of 0, 1, 2, ... replacements in a ``lead``
    time from a random time, and in the one before a replacement; and the
    replacements per unit of time."""
    every = models[0].interval
    if isinstance(models[0], Tested):
        found = _added_up(_test_windows(models, lead), fleet)
    else:
        found = refined(
            lambda m: _added_up(_block_windows(models, lead, m), fleet),
            fitting(STEPS, lead, every),
            _most_steps(models, lead),
            *(model.node for model in models),
        )
    used, asked = found[:, : np.flatnonzero(found.max(axis=0) > LEAST)[-1] + 1]
    return used, asked / asked.sum(), float(asked.sum()) / every


def _added_up(windows: _Windows, fleet: int) -> np.ndarray:
    """For ``fleet`` units of each kind in ``windows``: the chances of 0, 1,
    2, ... replacements from a random time, and how many demands an interval
    has that find 0, 1, 2, ... on order."""
    used, crossed = np.zeros(1), np.zeros(1)
    for (share, asked), units in windows:
        first, law = _fleet_of(units, fleet)
        law = law.sum(axis=0)
        end = first + len(law)
        if end > len(used):
            used, crossed = (
                np.pad(x, (0, end - len(x))) for x in (used, crossed)
            )
        used[first:end] += share * law
        crossed[first:end] += asked * law
    # Each running total from the nearer end, for the digits of a small one.
    below = np.cumsum(crossed)
    above = np.cumsum(crossed[::-1])[::-1] - crossed
    passed = np.cumsum(np.abs(crossed))
    return np.array(
        [used, np.where(2.0 * passed <= passed[-1], below, -above)]
    )


def _fleet_of(units: List[np.ndarray], fleet: int) -> Tuple[int, np.ndarray]:
    """The chances of each number (the last axis) over ``fleet`` units of each
    kind, from the first number that has one."""
    one = _cut(0, units[0])
    for law in units[1:]:
        one = _both(one, _cut(0, law))
    total: Optional[Tuple[int, np.ndarray]] = None
    while True:
        if fleet & 1:
            total = one if total is None else _both(total, one)
        fleet >>= 1
        if not fleet:
            assert total is not None
            return total
        one = _both(one, one)


def _both(
    a: Tuple[int, np.ndarray], b: Tuple[int, np.ndarray]
) -> Tuple[int, np.ndarray]:
    return _cut(a[0] + b[0], _sums(a[1], b[1]))


def _cut(first: int, law: np.ndarray) -> Tuple[int, np.ndarray]:
    """``law``, of the numbers from ``first`` on, between the first and the
    last that have a chance."""
    at = np.flatnonzero((law > _NONE).any(axis=0))
    return first + int(at[0]), law[:, at[0] : at[-1] + 1]


def _sums(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The chances of the sum of two independent numbers from the chances of
    each (the last axis), each summed term by term, for a small one's digits:
    row by row, one row alone with every one."""
    if a.shape[-1] > b.shape[-1]:
        a, b = b, a
    n = b.shape[-1]
    out = np.zeros((max(len(a), len(b)), a.shape[-1] + n - 1))
    for i in range(a.shape[-1]):
        out[:, i : i + n] += a[:, i, None] * b
    return out


# -- tested units ------------------------------------------------------------


def _test_windows(models: Sequence[Tested], lead: float) -> _Windows:
    """The windows of units tested on the same dates: the tests that a lead
    time can hold, from each place in the full tests' period."""
    x = in_steps(lead, models[0].interval, 1)
    fewer = math.ceil(x) - 1
    period = math.lcm(*(len(cycles(model)) for model in models))
    for place in range(period):
        for tests, share, asked in (
            (fewer, fewer + 1 - x, 1.0),
            (fewer + 1, x - fewer, -1.0),
        ):
            yield (share / period, asked / period), [
                _in_tests(model, tests, place + model.position)[None]
                for model in models
            ]


def _in_tests(model: Tested, tests: int, place: int) -> np.ndarray:
    """The chances of 0, 1, 2, ... replacements at ``tests`` tests one after
    another in the long run, the first of them at ``place``."""
    if not tests:
        return np.ones(1)
    cycle = cycles(model)
    per, n = cycle.shape
    share = shares(cycle)
    # The chance that a test at each place finds a failure.
    finds = per * share / float(share @ (cycle @ np.arange(n)))
    # The first replacement ends the cycle in progress, of a unit put in at a
    # test that is ``ago`` before the last one before these: a chance for each
    # ``ago``, whole periods apart from one place, so summed over those.
    rows = -(-(n + tests + 1) // per) + 1
    apart = np.pad(cycle, ((0, 0), (0, rows * per - n))).reshape(per, -1, per)
    lasts = apart[:, ::-1].cumsum(axis=1)[:, ::-1].reshape(per, -1)
    first = np.zeros(tests + 1)
    for q in range(per):
        ago = (place - 1 - q) % per
        first[1:] += finds[q] * lasts[q, ago + 1 : ago + 1 + tests]
    places = (place - 1 + np.arange(tests + 1)) % per
    return chances(at_tests(first, cycle, places))


def at_tests(
    first: np.ndarray, cycle: np.ndarray, places: np.ndarray
) -> np.ndarray:
    """The chances of 1 or more, 2 or more, ... replacements at tests ``0, 1,
    2, ...``, at ``places`` in the full tests' period: ``first`` the chances
    that the first is at each, and the next a ``cycle[q]`` more from one at
    the place ``q``."""
    size = len(places)
    now = first[:size]
    tails: List[float] = []
    while len(tails) < MAX_COUNT:
        tails.append(now.sum())
        if tails[-1] < LEAST:
            return np.array(tails)
        after = np.zeros(size)
        for q, chance in enumerate(cycle):
            at = np.where(places[: len(now)] == q, now, 0.0)
            if at.any():
                after += _then(at, chance[:size], size)
        now = after
    raise NotImplementedError(TOO_MANY)


def _then(a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """The first ``size`` chances of the sum of two whole numbers."""
    if len(a) * len(b) <= 4_000_000:
        out = np.convolve(a, b)[:size]
        return np.pad(out, (0, size - len(out)))
    a, b = (np.pad(x, (0, size - len(x))) for x in (a, b))
    return moved(a, b)


def cycles(model: Tested) -> np.ndarray:
    """A ``Tested`` model's cycles over ``0, 1, 2, ...`` tests, a row for
    each place (one, with tests that find every failure)."""
    cycle = np.atleast_2d(np.asarray(model.cycle, dtype=float))
    return np.concatenate([np.zeros((len(cycle), 1)), cycle], axis=1)


def shares(cycle: np.ndarray) -> np.ndarray:
    """The long-run share of the replacements at each place: the
    stationary distribution of the places the cycles move between."""
    per, n = cycle.shape
    if per == 1:
        return np.ones(1)
    moves = np.array(
        [
            np.bincount((q + np.arange(n)) % per, cycle[q], per)
            for q in range(per)
        ]
    )
    moves = moves / moves.sum(axis=1, keepdims=True)
    system = np.vstack([moves.T - np.eye(per), np.ones(per)])
    rhs = np.concatenate([np.zeros(per), [1.0]])
    share = np.maximum(np.linalg.lstsq(system, rhs, rcond=None)[0], 0.0)
    return share / share.sum()


# -- block replacement -------------------------------------------------------


def takes_time(model) -> bool:
    """Whether a unit's repairs or planned replacements take time (under
    block replacement, an interval then need not start with a new unit)."""
    zero = np.zeros(1)
    return any(
        time is not None and float(np.ravel(time(zero))[0]) < 1.0
        for time in (model.repair, model.maintenance)
    )


def _most_steps(models: Sequence[Block], lead: float) -> int:
    if not any(takes_time(model) for model in models):
        return MOST_STEPS
    # A row for each step that a window over a date can open in, and a column
    # for each from the first of them to where the last window ends.
    over = lead / models[0].interval
    before = min(over, 1.0)
    return int(math.sqrt(MOST_CELLS / (before * (before + over))))


#: One unit's chances of 0, 1, 2, ... replacements (the last axis) in windows
#: on a grid: that open at each of some points of the interval (0: just after
#: its date; the last point: just before the next one), end a number of steps
#: on, just after what is on a date there or just before it, and have a number
#: of dates in them.
_Law = Callable[[np.ndarray, int, bool, int], np.ndarray]


def _block_windows(models: Sequence[Block], lead: float, m: int) -> _Windows:
    """The windows of units block-replaced on the same dates, on a grid of
    ``m`` steps to the interval."""
    x = in_steps(lead, models[0].interval, m)
    parts = between(x, m)
    lengths = parts[0][0] - 1, parts[-1][0] + 1
    laws = [_law_of(model, m, *lengths) for model in models]
    points = np.arange(m)
    for steps, part in parts:
        # What was ordered just a lead time before a date's demands is in.
        date = -steps % m
        if date == 0 and steps < x:
            date = m
        for starts, length, after, share, asked in (
            (points, steps, True, 0.5 / m, 0.5),
            (points, steps + 1, False, 0.0, -0.5),
            (points + 1, steps - 1, True, 0.0, 0.5),
            (points + 1, steps, False, 0.5 / m, -0.5),
            (np.array([date]), steps, False, 0.0, 1.0),
            (np.array([date]), steps, True, 0.0, -1.0),
        ):
            dates = (starts + length - (not after)) // m
            for n in range(dates[0], dates[-1] + 1):
                alike = starts[dates == n], length, after, n
                yield (part * share, part * asked), [
                    law(*alike) for law in laws
                ]


def _law_of(model: Block, m: int, least: int, most: int) -> _Law:
    """A unit's chances in windows of ``least`` to ``most`` steps."""
    found = (_with_work if takes_time(model) else _in_no_time)(
        model, m, least, most
    )
    fails, more, over = found
    within = _within(fails, more)
    return lambda starts, length, after, dates: (
        over(starts, length, after, dates) if dates else within(starts, length)
    )


def _just(cycle: np.ndarray) -> np.ndarray:
    """The chance of just 0, 1, 2, ... failures (the first axis) in as many
    steps of one interval after a failure, 0 steps first, ``cycle`` the chance
    that the next one is 0, 1, 2, ... steps on."""
    now = np.eye(1, len(cycle))[0]
    within = [np.cumsum(now)]
    while within[-1][-1] >= LEAST:
        if len(within) > MAX_COUNT:
            raise NotImplementedError(TOO_MANY)
        now = moved(now, cycle)
        within.append(np.cumsum(now))
    out = np.array(within)
    return np.pad(out[:-1] - out[1:], ((0, 0), (1, 0)))


def _within(fails: np.ndarray, just: np.ndarray):
    """The chances in windows with no date in them, from how many ``fails``
    fall in each step of an interval in the long run and those that follow
    one (``_just``)."""

    def law(starts: np.ndarray, length: int) -> np.ndarray:
        after = np.where(np.arange(len(fails) + 1) <= length, just, 0.0)
        tails = moved(after, np.append(fails, 0.0))
        return chances(tails[:, starts + length]).T

    return law


def _in_no_time(model: Block, m: int, least: int, most: int):
    """A unit repaired and block-replaced in no time: how many fail in each
    step of an interval, those that follow a failure (``_just``), and the
    chances in windows over dates."""
    points = model.interval / m * np.arange(m + 1)
    dead, fails, _ = model.life.cells(points)
    cycle = model.life.moves(points)
    # The chance that each failure after a date, the first, second, ..., is in
    # each step: of a unit that lasts, those put in on the date before it dead
    # on arrival being the date's own.
    nth = [fails / (1.0 - dead)]
    while nth[-1].sum() >= LEAST:
        nth.append(moved(nth[-1], cycle))
    fails = np.sum(nth, axis=0)
    just = _just(cycle)
    # From a date on, and from each step up to the next date.
    new = chances(np.pad(np.cumsum(nth, axis=1), ((0, 0), (1, 0))))
    left = just[:, m - np.arange(m)] * fails
    left = np.cumsum(left[:, ::-1], axis=1)[:, ::-1]
    left = chances(np.pad(left, ((0, 0), (0, 1))))
    also = 1 if dead <= LEAST else 1 + int(math.log(LEAST) / math.log(dead))
    if also > MAX_COUNT:
        raise NotImplementedError(TOO_MANY)
    date = np.append(0.0, (1.0 - dead) * dead ** np.arange(also))[None]
    whole = _sums(new[:, m][None], date)
    dates = {1: date}

    def over(
        starts: np.ndarray, length: int, after: bool, n: int
    ) -> np.ndarray:
        while n not in dates:
            last = max(dates)
            dates[last + 1] = _sums(dates[last], whole)
        up_to = _sums(left[:, starts].T, dates[n])
        return _sums(up_to, new[:, starts + length - n * m].T)

    return fails, just, over


class _Unit:
    """A block-replaced unit on a grid of ``m`` steps to the interval, from
    the step ``first`` to ``last``, the dates at the multiples of ``m``: how
    many are put in, fail and are back in each step, and apart from those, on
    each date from ``first`` on (the last axis; a row for each way that it
    began)."""

    def __init__(self, model: Block, m: int, first: int, last: int):
        self.at = np.append(
            first, np.arange(first // m + 1, last // m + 1) * m
        )
        self.at -= first
        self.ends = np.append(self.at[1:], last - first)
        points = model.interval / m * np.arange(len(self.at) * m + 1)
        self.dead, self.new, _ = model.life.cells(points[: m + 1])
        self.life = model.life.moves(points[: m + 1])
        self.repair = model.repair.moves(points)
        self.work = [
            self._from_a_date(time, points, m)
            for time in (model.repair, model.maintenance)
        ]

    def _from_a_date(self, time: Optional[Time], points: np.ndarray, m: int):
        """The chances that work begun on a date is over in each step after,
        and on each date from that one. Each cell's keeps its mean, which the
        middle of a step is not, by a share moved to the step beside it: not
        over a date, and just after one to the date itself."""
        if time is None:
            return np.zeros(len(points) - 1), np.eye(1, len(self.at))[0]
        none, chance, place = time.cells(points)
        back = chance * np.maximum(0.5 - place, 0.0)
        on = chance * np.maximum(place - 0.5, 0.0)
        on[m - 1 :: m] = 0.0
        dates = 2.0 * back[::m]
        back[::m] = 0.0
        over = chance - back - on
        over[::m] -= dates
        over[1:] += on[:-1]
        over[:-1] += back[1:]
        dates[0] += none
        return over, dates

    def out(self, put: np.ndarray, on: np.ndarray):
        """Of the units ``put`` in in each step and ``on`` each date: how many
        fail in each step, are dead on arrival on each date, and are up on
        each, and replaced."""
        fails, up = np.empty(put.shape), np.zeros(on.shape)
        for i, (a, b) in enumerate(zip(self.at, self.ends)):
            now, date = put[..., a:b], on[..., i, None]
            fails[..., a:b] = date * self.new[: b - a]
            if b > a:
                fails[..., a:b] += moved(now, self.life)
            if i + 1 < len(self.at):
                up[..., i + 1] = (
                    now.sum(axis=-1)
                    + on[..., i] * (1.0 - self.dead)
                    - fails[..., a:b].sum(axis=-1)
                )
        return fails, self.dead * on, up

    def back(self, fails: np.ndarray, dead: np.ndarray, up: np.ndarray):
        """When the units that take the place of those are put in, in each
        step and on each date."""
        put, on = moved(fails, self.repair), np.zeros(dead.shape)
        for begun, (over, dates) in zip((dead, up), self.work):
            for i, a in enumerate(self.at):
                if begun[..., i].any():
                    each = begun[..., i, None]
                    put[..., a:] += each * over[: put.shape[-1] - a]
                    on[..., i:] += each * dates[: len(self.at) - i]
        return put, on


class _Interval(NamedTuple):
    """An interval as it is in the long run: how many units are ``put`` in in
    each step and ``on`` its date, how many fail in each step (``fails``), and
    how many replacements it has (``used``); and the chances that the unit
    whose work goes on over the date, or began on it, is ``back`` in each step
    from there and on each date."""

    put: np.ndarray
    on: float
    fails: np.ndarray
    used: float
    back: Tuple[np.ndarray, np.ndarray]


def _settled(model: Block, m: int) -> _Interval:
    """An interval of ``m`` steps once each is as the one before."""
    reach = 1
    while reach < _LONGEST and _outlasts(model, reach) > LEAST:
        reach *= 2
    if _outlasts(model, reach) > _LONGER:
        raise NotImplementedError(
            f"A repair or block replacement lasting more than {_LONGEST} "
            "block intervals is likely: count the spares by simulation "
            "instead."
        )
    steps, dates = (reach + 1) * m, reach + 2
    unit = _Unit(model, m, 0, steps)
    here, today = np.arange(steps) < m, np.arange(dates) < 1
    back = np.zeros(steps), np.eye(1, dates)[0]
    last: Optional[_Interval] = None
    for _ in range(MAX_COUNT):
        put, on, fails, used = np.zeros(steps), 0.0, np.zeros(steps), 0.0
        later, after = np.zeros(steps), np.zeros(dates)
        now, date = back
        while True:
            later, after = later + now * ~here, after + date * ~today
            now, date = now * here, date * today
            if now.sum() + date.sum() < LEAST:
                break
            put, on = put + now, on + date[0]
            out = unit.out(now, date)
            fails, used = fails + out[0], used + sum(x.sum() for x in out)
            now, date = unit.back(*out)
        whole = later.sum() + after.sum()
        back = (
            np.append(later[m:], np.zeros(m)) / whole,
            np.append(after[1:], 0.0) / whole,
        )
        found = _Interval(put[:m], on, fails[:m], used, back)
        if last is not None and all(
            np.abs(a - b).max() < 1e-15
            for a, b in zip((found.fails, *back), (last.fails, *last.back))
        ):
            return found
        last = found
    raise NotImplementedError(
        "Its repairs and replacements keep step with the dates of its block "
        "replacement: count the spares by simulation instead."
    )


def _outlasts(model: Block, intervals: int) -> float:
    """The chance that a repair, or a block replacement if that is likelier,
    goes on for longer than so many intervals."""
    end = np.array([intervals * model.interval])
    works = (model.repair, model.maintenance)
    return 1.0 - min(float(work(end)[0]) for work in works if work is not None)


def per_time(model: Block) -> float:
    """The replacements per unit of time in the long run of a unit whose
    repairs or block replacements take time."""
    used = refined(
        lambda m: np.array([_settled(model, m).used]),
        STEPS,
        MOST_STEPS,
        model.node,
    )
    return float(used[0]) / model.interval


def from_new(model: Block, end: float) -> np.ndarray:
    """The chances of 0, 1, 2, ... replacements by ``end``, past the first
    date, of a unit put in at 0 whose repairs or block replacements take
    time."""

    def by_the_end(m: int) -> np.ndarray:
        parts = between(in_steps(end, model.interval, m), m)
        size = parts[-1][0]
        unit = _Unit(model, m, 0, size)
        now = unit.out(np.zeros(size), np.eye(1, len(unit.at))[0])
        tails: List[float] = []
        while not tails or tails[-1] >= LEAST:
            if len(tails) > MAX_COUNT:
                raise NotImplementedError(TOO_MANY)
            if tails:
                now = unit.out(*unit.back(*now))
            fails, dead, up = now
            tails.append(
                sum(
                    part
                    * float(
                        fails[:steps].sum()
                        + (dead + up)[unit.at < steps].sum()
                    )
                    for steps, part in parts
                )
            )
        return chances(np.array(tails))

    return refined(
        by_the_end,
        fitting(STEPS, end, model.interval),
        int(MOST_NEW * model.interval / end),
        model.node,
    )


def _with_work(model: Block, m: int, least: int, most: int):
    """A unit whose repairs or block replacements take time: how many fail in
    each step of an interval, those that follow a failure (``_just``), and
    the chances in windows over dates."""
    long = _settled(model, m)
    # A row for each point that a window over the date at the interval's end
    # can open at, and a column for each step from the first such point to
    # where the last window ends.
    first, last = max(m - most, 0), m + most
    opens, steps = np.arange(first, m + 1), np.arange(first, last)
    unit = _Unit(model, m, first, last)

    def since(began: np.ndarray, by: np.ndarray, size: int) -> np.ndarray:
        # What began in a step before the window opens, and is over in it.
        early = np.append(began[:first], np.zeros(size))
        lag = np.arange(size) - np.arange(m - first)[:, None]
        each = np.where(lag >= 0, by[lag], 0.0) * began[first:, None]
        rows = np.vstack([moved(early, by)[first:], each])
        return np.cumsum(rows, axis=0) * (steps[:size] >= opens[:, None])

    # The unit in service as the window opens: it fails, or is up on the date.
    up_then = np.append(0.0, np.cumsum(long.put - long.fails))[first:]
    up_then += long.on * (1.0 - unit.dead)
    failing = since(long.put, unit.life, m - first)
    failing += (
        long.on * unit.new[first:] * (steps[: m - first] >= opens[:, None])
    )
    # The one put in if none is: it was down as the interval began, was dead
    # on arrival then, or failed since.
    dates = len(unit.at)
    dead = long.on * unit.dead
    over, on_dates = (
        _fit(back, n) + dead * _fit(repaired, n)
        for back, repaired, n in zip(long.back, unit.work[0], (last, dates))
    )
    put = since(long.fails, unit.repair, last - first)
    put += over[first:] * (steps >= opens[:, None])
    on = np.tile(on_dates * (np.arange(dates) > 0), (len(opens), 1))

    ends = opens[:, None] + np.arange(least, most + 1)
    fails, dead_on, up = unit.out(put, on)
    fails[:, : m - first] += failing
    up[:, 1] += up_then - failing.sum(axis=1)
    tails: List[np.ndarray] = []
    while not tails or tails[-1].max() >= LEAST:
        if len(tails) > MAX_COUNT:
            raise NotImplementedError(TOO_MANY)
        if tails:
            fails, dead_on, up = unit.out(*unit.back(fails, dead_on, up))
        by_step = np.cumsum(fails, axis=1)
        by_date = np.cumsum(dead_on + up, axis=1)
        within = np.take_along_axis(by_step, ends - 1 - first, 1)
        tails.append(
            np.stack(
                [
                    within + np.take_along_axis(by_date, at // m, 1)
                    for at in (ends - 1, ends)
                ]
            )
        )
    found = chances(np.array(tails))

    def windows(
        starts: np.ndarray, length: int, after: bool, n: int
    ) -> np.ndarray:
        return found[:, int(after), starts - first, length - least].T

    return long.fails, _just(moved(unit.life, unit.repair[:m])), windows


def _fit(x: np.ndarray, size: int) -> np.ndarray:
    """``x`` as an array of ``size``, cut or with zeros after it."""
    return np.pad(x, (0, max(size - len(x), 0)))[:size]
