"""Units replaced as they fail, and at an age if they reach it: their
replacements from new, and in a lead time in the long run.

A unit's up time ends at its failure, or at its replacement age if that comes
first. It is then down, for a repair after a failure and for maintenance after
a planned replacement, and a new unit is put in as that ends. So the times
between one new unit and the next, an up time and its down time each, are
independent, and the new units are followed one after another. Just ``s``
replacements fall before the end of the time counted to if

- the last new unit put in before it was put in after the ``s``-th
  replacement, and is up to the end; or
- one put in after the ``s - 1``-th is replaced before it, and is not back by
  the end.

Each is a sum of products of chances, with nothing taken from 1 or from
another, so a small chance keeps its digits.

**In the long run** a random time finds a unit up or down, with what is left of
its up or down time spread as the chance that one lasts longer; and a
replacement finds those in the lead time before it as they come in the lead
time after one, the times between replacements being the same looking back as
forward.

It is all on a grid with the replacement age on it (``_durations``). What falls
on a point for sure, a replacement at the age or a unit put in at once after
one, is kept on it, apart from what is spread over the steps: a replacement at
the end itself is left out in full, so that windows one after another add up.
"""

from dataclasses import dataclass, fields
from functools import cached_property
from typing import (
    Any,
    Callable,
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
    fitting,
    in_steps,
    moved,
    moving,
    refined,
)
from repyability.utils.vectors import dot

#: The steps of the coarsest grid, to the shorter of the time counted to and
#: the replacement age; and the most of the finest, to the time.
STEPS, MOST_STEPS = 32, 2**17

#: What there is over each step, spread evenly, and on each point.
_Pair = Tuple[np.ndarray, np.ndarray]


#: A life that no unit comes to the end of: one that the age alone ends.
NEVER = Time(np.zeros_like, np.zeros(0), np.ones_like)


class Replacements(NamedTuple):
    """What a component's replacements follow: its life, its repair time and
    its maintenance time (None for maintenance in no time), its replacement
    age (``inf`` for none), the mean length of its cycle, the ``component``
    itself (None if its life is not that of a new unit, but goes on through
    tasks that restore it) and its ``node``."""

    life: Time
    repair: Time
    maintenance: Optional[Time]
    age: float
    mean_cycle: float
    component: Any
    node: Any

    @property
    def reaches(self) -> float:
        """The chance that a unit is replaced at the age."""
        return _over(self.life, self.age) if self.age < np.inf else 0.0


def from_new(model: Replacements, end: float) -> np.ndarray:
    """The chances of 0, 1, 2, ... replacements by ``end`` of a unit put in at
    0."""
    return refined(
        lambda m: _Unit(model, end, m).from_new(),
        *_steps(model, end),
        model.node,
    )


def in_a_lead_time(
    model: Replacements, lead: float
) -> Tuple[np.ndarray, np.ndarray]:
    """The chances of 0, 1, 2, ... replacements in a ``lead`` time from a
    random time in the long run, and in the one before a replacement."""
    longer = _longer(model, lead) / model.mean_cycle

    def on(m: int) -> np.ndarray:
        unit = _Unit(model, lead, m)
        used, found = unit.from_any_time(longer), unit.after_one()
        size = max(len(used), len(found))
        return np.array([np.pad(x, (0, size - len(x))) for x in (used, found)])

    used, found = refined(on, *_steps(model, lead), model.node)
    return used, found


def _steps(model: Replacements, end: float) -> Tuple[int, int]:
    """The steps of the coarsest grid and the most of the finest, to the age or
    to ``end`` if none reaches the age before."""
    every = min(model.age, end)
    return fitting(STEPS, end, every), int(MOST_STEPS * every / end)


@dataclass(frozen=True)
class _Law:
    """Where a duration takes what it follows, on a grid. What is spread evenly
    over a step goes on by whole ``steps``, by the chance of each number; and
    what is on a point, to the steps after it, ``spread`` evenly over each, and
    to the points from it (``on``). ``past`` is the chance of any longer."""

    steps: np.ndarray
    spread: np.ndarray
    on: np.ndarray
    past: float

    def after(self, what: _Pair) -> _Pair:
        """``what`` there is, this duration later."""
        spread, on = what
        if spread.any():
            spread = self._from_steps(spread)
        if on.any():
            more, on = self._from_points(on)
            spread = spread + more
        return spread, on

    @cached_property
    def _from_steps(self) -> Callable[[np.ndarray], np.ndarray]:
        return moving(self.steps)

    @cached_property
    def _from_points(self) -> Callable[[np.ndarray], np.ndarray]:
        return moving(np.array([self.spread, self.on]))

    def then(self, other: "_Law") -> "_Law":
        """This duration and then the ``other``."""
        later = other.after((self.spread, self.on))
        return _Law(moved(self.steps, other.steps), *later, np.nan)

    def lasts(self) -> _Pair:
        """The chance that it lasts to a point 0, 1, 2, ... steps on from
        another, and from somewhere in the step before. (From the point itself
        there is nothing for it to last to: 0.)"""
        longer = self.past + np.cumsum((self.spread + self.on)[::-1])[::-1]
        over = longer - self.on - self.spread / 2.0
        longer[0] = 0.0
        return over, longer


def _one_of(*laws: Tuple[float, _Law]) -> _Law:
    """One of the ``laws``, each by its share."""

    def mixed(part: str) -> Any:
        return sum(share * getattr(law, part) for share, law in laws)

    return _Law(*(mixed(part.name) for part in fields(_Law)))


def _work(time: Optional[Time], points: np.ndarray) -> _Law:
    """Where a repair or a maintenance time takes what it follows. From a point
    each cell's chance keeps its mean, which the middle of a step is not, by a
    share of it on the point it is nearer to."""
    size = len(points) - 1
    if time is None:
        at_once = np.eye(1, size)[0]
        return _Law(at_once, np.zeros(size), at_once, 0.0)
    none, chance, place = time.cells(points)
    on = chance * np.maximum(1.0 - 2.0 * place, 0.0)
    on[1:] += (chance * np.maximum(2.0 * place - 1.0, 0.0))[:-1]
    on[0] += none
    spread = 2.0 * chance * np.minimum(place, 1.0 - place)
    return _Law(time.moves(points), spread, on, _over(time, points[-1]))


def _over(time: Time, t: float) -> float:
    """The chance that ``time`` is more than ``t``."""
    return float(time.over(np.array([t]))[0])


class _Unit:
    """A unit on a grid of ``m`` steps to its replacement age (to ``end``, if
    none reaches the age before)."""

    def __init__(self, model: Replacements, end: float, m: int):
        every = min(model.age, end)
        self.ends = between(in_steps(end, every, m), m)
        size = self.ends[-1][0] + 1
        points = every / m * np.arange(size + 1)
        # An up time ends at a failure before the age, or at the age.
        failing = Time(
            lambda t: model.life(np.minimum(t, model.age)), model.life.knots
        )
        none, chance, _ = failing.cells(points)
        reaches = model.reaches
        within = model.age < end
        self.fails = _Law(
            failing.moves(points),
            chance,
            none * np.eye(1, size)[0],
            _over(model.life, min(points[-1], model.age)) - reaches,
        )
        at_the_age = within * np.eye(1, size, m)[0]
        self.planned = _one_of(
            (
                reaches,
                _Law(at_the_age, 0.0 * points[1:], at_the_age, 1.0 - within),
            )
        )
        self.repair, self.kept = (
            _work(time, points) for time in (model.repair, model.maintenance)
        )
        self.down = _one_of((1.0 - reaches, self.repair), (reaches, self.kept))
        self.cycle = _one_of(
            (1.0, self.fails.then(self.repair)),
            (1.0, self.planned.then(self.kept)),
        )
        self.up = _one_of((1.0, self.fails), (1.0, self.planned)).lasts()
        gone = [
            _still(law, work.lasts())
            for law, work in (
                (self.fails, self.repair),
                (self.planned, self.kept),
            )
        ]
        self.gone = gone[0][0] + gone[1][0], gone[0][1] + gone[1][1]
        self.rate = every / m / model.mean_cycle  # in a step

    def from_new(self) -> np.ndarray:
        size = len(self.up[0])
        return self._followed([0.0], [(np.zeros(size), np.eye(1, size)[0])])

    def after_one(self) -> np.ndarray:
        """From a replacement."""
        now = np.zeros(len(self.up[0])), np.eye(1, len(self.up[0]))[0]
        return self._followed(
            [self._at_the_end(now, self.down.lasts())],
            [(self.down.spread, self.down.on)],
        )

    def from_any_time(self, longer: float) -> np.ndarray:
        """From a random time in the long run, at which what is left of an up
        or a down time is more than the time counted to with a chance of
        ``longer``."""
        none = np.zeros(len(self.up[0]))
        first = (self.rate * self.down.lasts()[0], none)
        gone, back = 0.0, [none, none]
        for law, work in (
            (self.fails, self.repair),
            (self.planned, self.kept),
        ):
            left = (self.rate * law.lasts()[0], none)
            gone += self._at_the_end(left, work.lasts())
            back = [a + b for a, b in zip(back, work.after(left))]
        return self._followed([longer, gone], [first, (back[0], back[1])])

    def _followed(
        self, chances: Sequence[float], put_in: Sequence[_Pair]
    ) -> np.ndarray:
        """The chances of 0, 1, 2, ... replacements by the end: those of
        ``chances``, and those from the units ``put_in`` after each number of
        them, and all that follow."""
        found: List[float] = list(chances)
        spread, on = np.zeros((2, len(self.up[0])))
        s = 0
        while s < len(put_in) or self._before(spread, on) >= LEAST:
            if s > MAX_COUNT:
                raise NotImplementedError(TOO_MANY)
            if s:
                spread, on = self.cycle.after((spread, on))
            if s < len(put_in):
                spread, on = spread + put_in[s][0], on + put_in[s][1]
            found.extend([0.0] * (s + 2 - len(found)))
            found[s] += self._at_the_end((spread, on), self.up)
            found[s + 1] += self._at_the_end((spread, on), self.gone)
            s += 1
        return np.array(found)

    def _before(self, spread: np.ndarray, on: np.ndarray) -> float:
        return sum(
            part * float((spread + on)[:steps].sum())
            for steps, part in self.ends
        )

    def _at_the_end(self, what: _Pair, lasts: _Pair) -> float:
        """The chance that what there is ``lasts`` to the end."""
        (spread, on), (over, longer) = what, lasts
        return sum(
            part
            * (
                dot(spread[:steps], over[steps - 1 :: -1])
                + dot(on[: steps + 1], longer[steps::-1])
            )
            for steps, part in self.ends
        )


def _still(first: _Law, lasts: _Pair) -> _Pair:
    """As ``_Law.lasts``: the chance that the ``first`` duration ends before
    the point, and what follows it then ``lasts`` to it."""
    over, longer = lasts
    there = moved(over, first.spread)
    before = np.append(0.0, there[:-1])
    return (
        moved(over, first.on) + (before + there) / 2.0,
        moved(longer, first.on) + before,
    )


def _longer(model: Replacements, time: float) -> float:
    """How much of an up time, and of its down time, there is past ``time``, on
    average."""
    from repyability.rbd._mean_lifetime import mean_lifetime

    reaches = model.reaches
    parts = [
        (1.0, model.life, model.age),
        (1.0 - reaches, model.repair, np.inf),
    ]
    if model.maintenance is not None:
        parts.append((reaches, model.maintenance, np.inf))

    def past(duration: Time, until: float) -> float:
        def left(t: np.ndarray) -> np.ndarray:
            return np.where(time + t < until, duration.over(time + t), 0.0)

        if left(np.zeros(1))[0] <= 0.0:
            return 0.0
        knots = duration.knots - time
        ends = [until - time] if until < np.inf else []
        return mean_lifetime(left, knots[knots > 0.0], ends)

    return sum(
        share * past(duration, until) for share, duration, until in parts
    )
