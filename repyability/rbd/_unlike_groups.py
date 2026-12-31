"""Groups of units that differ, worked out by when each of them has failed
(:mod:`._by_failures`): units that share a load, and several units running
with spares that differ."""

import functools
import itertools
import math
from typing import Dict, Hashable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ._by_exponentials import ByExponentialsSurvival
from ._by_failures import (
    ANY,
    LATER,
    Ages,
    ByFailuresSurvival,
    Own,
    Sets,
    Which,
    apart,
    last_of,
    may_end_from,
    quantiles,
    with_unit,
)
from ._by_failures_curve import Curve
from ._dependent_lifetimes import _JUMP, TabulatedLife
from ._rounded_ends import RoundedEndsSurvival
from ._tabulated import INSTANT, tabulated_life

#: How far a density may jump, times the time it does.
_STEP = 1e-3
#: With two units running, as many spares are as quickly worked out by when
#: each failed as by when each is to fail.
_AS_QUICK = 3


def ends_evenly(model) -> bool:
    """Whether a life ends evenly from when it first may on: with no steps,
    no chance of ending at one instant after 0, and a density that does not
    jump."""
    life = tabulated_life(model)
    if not life.settled or np.any(life.jumps[life.where > 0.0] > _JUMP):
        return False
    at = life.breaks[life.breaks > may_end_from(life)]
    step = life.density(at) - life.density(at * (1.0 - 8.0 * INSTANT))
    return bool(np.all(np.abs(step) * at <= _STEP))


class _Any:
    """A unit that may do whatever it may do, surely: the ways that failures
    can come are those that it gives a chance."""

    def __init__(self, unit: Ages):
        self.now, self.never = (float(x > 0.0) for x in (unit.now, unit.never))
        self._ends = float(unit.ends)

    def __call__(self, age, rows, since=None) -> list:
        return [np.full(1, 1.0 if row == 1 else self._ends) for row in rows]


def _least_power(units: Sequence[Ages]) -> float:
    return min([unit.power for unit in units if unit.begins == 0.0] + [1.0])


def _orders(
    alike: Sequence[Hashable], options: Sequence
) -> Iterator[Tuple[tuple, int]]:
    """The ways to give each unit one of the ``options``, none of them twice
    but None, those that are ``alike`` (equal) taken together: with how many
    ways each stands for."""
    for some in itertools.product(options, repeat=len(alike)):
        taken = [at for at in some if at is not None]
        if len(set(taken)) < len(taken):
            continue
        ways = 1
        for kind in set(alike):
            mine = [at for at, a in zip(some, alike) if a == kind]
            rank = [last_of(at) for at in mine]
            if rank != sorted(rank):
                break
            ways *= math.perm(len(mine), len(mine) - mine.count(None))
        else:
            yield some, ways


def _with_life(
    sets: Sets, unit, ages, paces, own, for_ever: bool, since, new=True
) -> Sets:
    """``with_unit``, of a unit of some ``ages`` at each of the failures (its
    last age counts even if there is none), which it comes to at some
    ``paces`` (None before it runs): any of them may be its own, or its
    ``own`` alone, or none. It may be dead on arrival, if it is ``new``."""
    ends = [
        (
            unit(ages[at], (0,), since)[0] * pace
            if pace is not None and own in (ANY, at)
            else None
        )
        for at, pace in enumerate(paces)
    ]
    lasts = None
    if own in (ANY, LATER, None):
        lasts = unit.never if for_ever else unit(ages[-1], (1,))[0]
        lasts = None if for_ever and not unit.never else lasts
    dead = unit.now if new and own in (ANY, None) else 0.0
    return with_unit(sets, lasts, ends, dead)


def _still_whole(sets: Sets, failures: int, dead: int, units: int) -> Sets:
    """Those of the ``sets`` that so many ``units`` more can make up to so
    many failures after 0 and ``dead`` ones."""
    return {
        (some, n): value
        for (some, n), value in sets.items()
        if n <= dead and failures - some.bit_count() + dead - n <= units
    }


def _lost(own: Which, dead: int) -> bool:
    """Whether what a spare is to do is to be found, at the call that it is
    for, to have been lost as it waited: that failure is its ``own`` then."""
    return isinstance(own, tuple) and own[1] == own[0] - dead


def _added(gaps: list) -> list:
    """The sums of the first one, two and so on of the ``gaps`` (0 if there
    are none)."""
    return list(itertools.accumulate(gaps)) or [0.0]


def _add(sets: Sets, more: Sets, chance) -> None:
    """Add to the ``sets`` some ``more``, with a ``chance``."""
    for key, value in more.items():
        value = value * chance
        sets[key] = sets[key] + value if key in sets else value


class UnlikeLoadSurvival(ByFailuresSurvival):
    """Numerical lifetime distribution of units that share a load, each with a
    life of its own and its own answer to the load.

    Parameters
    ----------
    units : sequence of lifetime models
        How long each lasts, in years of a unit that ages at a rate of 1.
    rates : array_like
        How fast each unit ages (a row each) while 1, 2, ... units run.
    k : int
        How many units must run.
    """

    def __init__(self, units: Sequence, rates, k: int):
        self.models, self._k = list(units), k
        self._rates = np.asarray(rates, dtype=float)
        self._lost = len(self.models) - k

    @classmethod
    def takes(cls, units: Sequence, rates, k: int) -> bool:
        """Whether the group can lose few enough units, whose ``rates`` are
        numbers wherever they come to matter, and which fail evenly from when
        they first may on."""
        used = np.asarray(rates)[:, k - 1 :]
        return (
            len(used) - k <= cls.most
            and bool(np.all((used > 0.0) & np.isfinite(used)))
            and all(ends_evenly(unit) for unit in units)
        )

    @functools.cached_property
    def powers(self):
        return _least_power(self.units), 1.0

    @functools.cached_property
    def times(self):
        out = [
            quantiles(life) / rate
            for life, row in zip(self._lives, self._rates[:, self._k - 1 :])
            for rate in {row.max(), row.min(), row[-1]}
        ]
        return np.unique(np.concatenate(out))

    @functools.cached_property
    def dead_at_once(self):
        by = np.ones(1)
        for unit in self.units:
            by = np.convolve(by, [1.0 - unit.now, unit.now])
        return float(by[self._lost + 1 :].sum())

    @functools.cached_property
    def _never(self):
        # As many units as it needs never do: each of the others does.
        lasting = np.ones(1)
        for unit in self.units:
            lasting = np.convolve(lasting, [1.0 - unit.never, unit.never])
        return float(lasting[self._k :].sum()), True

    def paces(self, unit, own, dead, count):
        left = len(self.models) - dead
        return [self._rates[unit, left - 1 - i] for i in range(count)]

    def _changes(self, then):
        return [self._lost]

    def _own_failures(self, dead, count, changes, then):
        # (One that ages faster the more there are would be bound from both
        # sides: it is taken with the others.)
        late = [
            i
            for i, unit in enumerate(self.units)
            if unit.begins > 0.0
            and np.all(np.diff(self._rates[i, self._k - 1 :]) <= 0.0)
        ]
        alike = [(id(self.units[i]), *self._rates[i]) for i in late]
        units, ones = [_Any(unit) for unit in self.units], [np.ones(1)] * count
        for some, ways in _orders(alike, [*range(count), None]):
            own: Own = dict(zip(late, some))
            if self.sums(ones, dead, own, "any", units, {})[0] > 0.0:
                yield own, ways

    def sums(self, gaps, dead, own, then, units, since):
        count, points = len(gaps), len(gaps[0])
        sets: Sets = {(0, 0): np.ones(points)}
        for i, unit in enumerate(units):
            paces = self.paces(i, None, dead, count)
            ages = _added([pace * gap for pace, gap in zip(paces, gaps)])
            mine, known = own.get(i, ANY), since.get(i)
            sets = _with_life(sets, unit, ages, paces, mine, False, known)
            sets = _still_whole(sets, count, dead, len(units) - 1 - i)
        return sets.get(((1 << count) - 1, dead), np.zeros(points))


class UnlikeSparesSurvival(ByFailuresSurvival):
    """Numerical lifetime distribution of standby with several units running,
    whatever its spares, which are called on in turn.

    Parameters
    ----------
    models : sequence of lifetime models
        The units, the ``k`` that start first.
    k : int
        How many run.
    switching, starting : sequence of float
        For each spare, the chances that its switch works and that it
        starts.
    dormancy : float, optional
        How fast a spare ages as it waits, by default 0.
    """

    def __init__(
        self,
        models: Sequence,
        k: int,
        switching: Sequence[float],
        starting: Sequence[float],
        dormancy: float = 0.0,
    ):
        self.models, self._k = list(models), k
        self._works, self._starts = list(switching), list(starting)
        self._dormancy = float(dormancy)

    @classmethod
    def takes(cls, models: Sequence, k: int) -> bool:
        """Whether there are few enough spares, and each unit fails evenly
        from when it first may on."""
        return len(models) - k <= cls.most and all(
            ends_evenly(model) for model in models
        )

    @functools.cached_property
    def powers(self):
        return _least_power(self.units), _least_power(self.units[self._k :])

    @functools.cached_property
    def times(self):
        each = [quantiles(life) for life in self._lives]
        first, spares = each[: self._k], each[self._k :]
        so_far: List[np.ndarray] = []
        if any(len(x) for x in first):
            so_far.append(np.max([x for x in first if len(x)], axis=0))
        so_far = list(
            itertools.accumulate([*so_far, *(x for x in spares if len(x))])
        )
        return np.unique(np.concatenate([*each, *so_far]))

    def breaks(self, then):
        starts = super().breaks(then)
        if self._dormancy > 0.0 and len(starts):
            # A spare may be lost, as it waits, from so long on.
            waits = [x.begins / self._dormancy for x in self.units[self._k :]]
            starts = np.append(starts, [x for x in waits if x > starts[0]])
        return apart(starts)

    def _called(
        self, i: int, unit, when, own: Which = ANY, dead: int = 0, since=None
    ) -> Tuple:
        """Of the ``i``-th spare, called on at a time (None: at 0): the
        chance that it does not come to run, but the next is called on; and
        that its switch fails. One with a guaranteed period is lost as it
        waits if that is what it is to do (its ``own``), and not else."""
        if _lost(own, dead):
            return unit(self._dormancy * when, (2,), since)[0], 0.0
        s, p = self._works[i], self._starts[i]
        if when is None or self._dormancy == 0.0:
            return s * (1.0 - p) + s * p * unit.now, 1.0 - s
        lasts, ended = unit(self._dormancy * when, (1, 2))
        ended = unit.now + (ended if own == ANY else 0.0)
        return ended + lasts * s * (1.0 - p), lasts * (1.0 - s)

    @functools.cached_property
    def dead_at_once(self):
        dead = np.ones(1)
        for unit in self.units[: self._k]:
            dead = np.convolve(dead, [1.0 - unit.now, unit.now])
        out = 0.0
        for i, unit in enumerate(self.units[self._k :]):
            passed, fails = self._called(i, unit, None)
            out += dead[1:].sum() * fails
            some = dead * passed
            some[0] = dead[0]
            some[:-1] += dead[1:] * (1.0 - passed - fails)
            dead = some
        return out + float(dead[1:].sum())

    @functools.cached_property
    def _never(self):
        k = self._k
        if sum(unit.never > 0.0 for unit in self.units) < k:
            return 0.0, True
        if self._dormancy == 0.0 or all(s == 1.0 for s in self._works):
            # Every unit that runs fails, but those that never do, and calls
            # on the next spare: whenever that is.
            lasting = np.ones(1)
            for unit in self.units[:k]:
                lasting = np.convolve(lasting, [1.0 - unit.never, unit.never])
            for unit, s, p in zip(self.units[k:], self._works, self._starts):
                more = lasting[:k] * s * p * unit.never
                lasting[:k] *= s * (1.0 - p * unit.never)
                lasting[1:] += more
            return float(lasting[k]), True
        # A spare that is lost as it waits needs no switch, so that it matters
        # when each is called on: over the time of the last failure of all.
        if not self._fails_later:
            return 1.0 - self.dead_at_once, True
        at_once = [
            self.sums([], dead, {}, "lasts", self.units, {})[0]
            for dead in range(min(k, len(self._works)) + 1)
        ]
        if not self._parts("lasts"):
            return float(sum(at_once)), True
        last = Curve(self, "lasts")
        return float(sum(at_once) + last.whole), last.settled

    def paces(self, unit, own, dead, count):
        # A spare waits until the call that it answers.
        waits = max(own[0] - dead + 1, 0) if unit >= self._k else 0
        return [self._dormancy if i < waits else 1.0 for i in range(count)]

    def _changes(self, then):
        return range(0 if then == "fails" else 1, len(self._works) + 1)

    def _own_failures(self, dead, count, changes, then):
        k = self._k
        late = [i for i, unit in enumerate(self.units) if unit.begins > 0.0]
        first, spares = [i for i in late if i < k], [i for i in late if i >= k]
        units, ones = [_Any(unit) for unit in self.units], [np.ones(1)] * count
        # A spare may answer a call, and then fail at a later failure; or be
        # found, at a call after 0, to have been lost as it waited.
        waits = changes + (then == "fails") if self._dormancy > 0.0 else 0
        answers = [
            [None]
            + [
                (call, last)
                for call in range(min(changes, i - k + 1))
                for last in range(max(call - dead + 1, 0), count)
            ]
            + [
                (call, call - dead)
                for call in range(dead, min(waits, i - k + 1))
            ]
            for i in spares
        ]
        alike = [id(self.units[i]) for i in first]
        for some, ways in _orders(alike, [*range(count), None]):
            for others in itertools.product(*answers):
                ran = [at for at in others if at and not _lost(at, dead)]
                calls = [at[0] for at in ran]
                last = [last_of(at) for at in (*some, *ran)]
                last = [at for at in last if at != LATER]
                if len(set(last)) < len(last) or calls != sorted(set(calls)):
                    continue
                own: Own = dict(zip(first + spares, some + others))
                if self.sums(ones, dead, own, then, units, {})[0] > 0.0:
                    yield own, ways

    def sums(self, gaps, dead, own, then, units, since):
        count, points = len(gaps), len(gaps[0]) if gaps else 1
        for_ever, whole = then == "lasts", ((1 << count) - 1, 0)
        calls = dead + count - (not for_ever)
        when = _added(gaps)
        sets: Sets = {(0, 0): np.ones(points)}
        for i, unit in enumerate(units[: self._k]):
            mine, known = own.get(i, ANY), since.get(i)
            sets = _with_life(
                sets, unit, when, [1.0] * count, mine, for_ever, known
            )
            sets = _still_whole(sets, count, dead, len(units) - 1 - i)
        # What they came to, by how many calls have been answered: one to
        # each that was dead at 0, and then one to each failure.
        waits: Dict[int, Sets] = {
            0: {(x, 0): value for (x, n), value in sets.items() if n == dead}
        }
        answers = {
            at[0]: i
            for i, at in own.items()
            if isinstance(at, tuple) and not _lost(at, dead)
        }
        out = np.zeros(points)
        for i, unit in enumerate(units[self._k :]):
            mine, known = own.get(self._k + i, ANY), since.get(self._k + i)
            new: Dict[int, Sets] = {}
            if isinstance(mine, tuple):  # called on: no switch has failed
                out = np.zeros(points)
            for call, sets in waits.items():
                # (Its own call may come after those that are looked at.)
                if isinstance(mine, tuple) and min(mine[0], calls) != call:
                    continue
                if call == calls and then != "fails":
                    _add(new.setdefault(call, {}), sets, 1.0)
                    continue
                after = max(call - dead + 1, 0)
                asked = when[after - 1] if after else None
                lost = _lost(mine, dead)
                passed, fails = self._called(i, unit, asked, mine, dead, known)
                if call == calls:  # the last failure, if no spare comes
                    out = out + sets.get(whole, 0.0) * fails
                if lost or not isinstance(mine, tuple):
                    _add(new.setdefault(call, {}), sets, passed)
                if lost or call == calls:
                    continue
                if answers.get(call, self._k + i) != self._k + i:
                    continue
                runs = _with_life(
                    sets,
                    unit,
                    self._ages(gaps, asked, after),
                    [None] * after + [1.0] * (count - after),
                    last_of(mine) if isinstance(mine, tuple) else mine,
                    for_ever,
                    known,
                    new=False,
                )
                left = len(units) - self._k - 1 - i
                runs = _still_whole(runs, count, 0, left)
                chance = self._works[i] * self._starts[i]
                _add(new.setdefault(call + 1, {}), runs, chance)
            waits = new
        return out + waits.get(calls, {}).get(whole, 0.0)

    def _ages(self, gaps, asked, after: int) -> list:
        """How old a spare is at each failure, called on at a time (None: at
        0) with so many of them ``after``; 0 at those before."""
        if asked is None:
            return _added(gaps)
        waited = self._dormancy * asked
        ran = _added([0.0 * asked, *gaps[after:]])
        return [None] * (after - 1) + [waited + age for age in ran]


def unlike_spares(
    models: Sequence,
    k: int,
    switching: Sequence[float],
    starting: Sequence[float],
    dormancy: float,
) -> Optional[TabulatedLife]:
    """The lifetime distribution of standby with several units running and
    spares that differ (``UnlikeSparesSurvival``'s parameters), or None where
    there is none.

    With two or three running and more spares than that it is worked out from
    each unit's life as a sum of exponentials (``_by_exponentials``), if each
    may fail from new on, and evenly; and else by when each that has failed
    did, with few enough spares. With two running it may also be worked out by
    when each of them is to fail (``_rounded_ends``): that takes any number of
    spares, and lives with steps in them, but is slower to follow a life that
    starts to end late."""
    given = (models, k, switching, starting, dormancy)
    if ByExponentialsSurvival.takes(models, k):
        return ByExponentialsSurvival(*given)
    by_ends = RoundedEndsSurvival.takes(k, len(models) - k)
    if by_ends and len(models) - k > _AS_QUICK:
        if all(may_end_from(tabulated_life(model)) <= 0.0 for model in models):
            return RoundedEndsSurvival(*given)
    if UnlikeSparesSurvival.takes(models, k):
        group = UnlikeSparesSurvival(*given)
        if group.in_minutes():
            return group
    return RoundedEndsSurvival(*given) if by_ends else None
