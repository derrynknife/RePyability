"""Campaigns followed mission by mission: every way that one can go is
counted, by the guide's rules, with nothing of RePyability's.

Each place (a member's component) holds a unit that works, known by the
operating time at which it was new, or a failed one. In a mission each unit
that works fails in one of its phases or in none, by its life given its age;
the swaps and the repairs between missions follow from what has failed.
"""

import functools
import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Flying:
    """A leg: ``count`` missions of ``phases``, each ``(lasting, works)``.
    Repairs that take ``mends`` each are made in the ``window`` after each
    mission."""

    phases: Tuple[Tuple[float, Callable[[frozenset], bool]], ...]
    count: int = 1
    spares: bool = True
    mends: Optional[float] = None
    window: float = 0.0

    @property
    def lasting(self) -> float:
        return sum(lasting for lasting, _ in self.phases)


class State(NamedTuple):
    """Where a campaign has got to: when each place's unit was new (None if
    it has failed), the units left of each part, each member's repair under
    way (the place and the time left of it), and whether each member's
    missions have all succeeded in this leg, and so far, and its windows
    all ended with nothing to repair."""

    units: Tuple[Optional[float], ...]
    left: Tuple[int, ...]
    jobs: Tuple[Optional[Tuple[int, float]], ...]
    marks: Tuple[Tuple[bool, bool, bool], ...]


class Fleet:
    """A campaign of ``legs`` for ``members``, each a mapping of the
    components that are not new to an age, or to None for a failed one.

    ``lives`` are the components' lives, ``parts`` what part each is, and
    ``stock`` how many of each there are. A unit fitted later never fails at
    once.

    The results are by leg, along the last axis: ``leg`` and ``through`` are
    each member's chance of completing the leg, and every leg so far,
    ``every_leg`` and ``every_through`` every member's; ``ready`` the chance
    that each window ends with nothing to repair, and ``flown`` the missions
    completed; ``failures`` each place's failures, ``failed`` its chance of
    being failed at the end, and ``age`` the mean age of a unit that works
    then; ``issued`` the units used of each part and ``held`` the chance of
    each count of them left."""

    def __init__(self, legs, members, lives, stock, parts):
        self.lives, self.names = lives, list(members)
        self.places = [(m, c) for m in members for c in lives]
        self.part = [list(stock).index(parts[c]) for _, c in self.places]
        count, some = len(legs), len(self.names)

        def by(these):
            return {each: np.zeros(count) for each in these}

        self.leg, self.through = by(members), by(members)
        self.ready, self.flown = by(members), by(members)
        self.every_leg, self.every_through = np.zeros((2, count))
        self.failures, self.failed = by(self.places), by(self.places)
        self.age, self.issued = by(self.places), by(range(len(stock)))
        self.held = [np.zeros((count, n + 1)) for n in stock.values()]
        now, states = 0.0, {}
        for units, chance in self._start(members).items():
            marks = ((True, True, True),) * some
            start = State(units, tuple(stock.values()), (None,) * some, marks)
            states[start] = chance
        for k, leg in enumerate(legs):
            states = self._begun(k, leg, now, states)
            for _ in range(leg.count):
                states = self._flown(k, leg, now, states)
                now += leg.lasting
            self._ended(k, now, states)

    def _start(self, members) -> Dict[tuple, float]:
        """The units at the start, one that is new perhaps failing then."""
        states = {(): 1.0}
        for m, c in self.places:
            age, dead = members[m].get(c, 0.0), 1.0
            if age is not None:
                dead = 0.0 if age else float(self.lives[c].fails(0.0))
            states = {
                (*units, unit): chance * share
                for units, chance in states.items()
                for unit, share in (
                    (None if age is None else -age, 1 - dead),
                    (None, dead),
                )
                if share
            }
        return states

    def _begun(self, k, leg, now, states) -> Dict[State, float]:
        """The states with a leg's first swap made."""
        after: Dict[State, float] = defaultdict(float)
        for state, chance in states.items():
            units, left = self._swapped(k, leg, now, state, chance)
            marks = tuple((True, ok, True) for _, ok, _ in state.marks)
            after[State(units, left, (None,) * len(marks), marks)] += chance
        return after

    def _flown(self, k, leg, start, states) -> Dict[State, float]:
        """The states after a mission, its swap and its repairs."""
        size, some = len(self.lives), len(self.names)
        now = start + leg.lasting
        ways = functools.cache(functools.partial(self._ways, leg, start))
        after: Dict[State, float] = defaultdict(float)
        for state, before in states.items():
            mine = [
                state.units[i * size : (i + 1) * size] for i in range(some)
            ]
            for each in itertools.product(*map(ways, mine)):
                chance = before * np.prod([share for share, _, _ in each])
                units = tuple(unit for _, then, _ in each for unit in then)
                for place, was, new in zip(self.places, state.units, units):
                    if was is not None and new is None:
                        self.failures[place][k] += chance
                for name, (_, _, ok) in zip(self.names, each):
                    self.flown[name][k] += chance * ok
                units, left = self._swapped(
                    k, leg, now, state._replace(units=units), chance
                )
                units, jobs = self._mended(leg, now, units, state.jobs)
                marks = tuple(
                    (
                        leg_so_far and ok,
                        so_far and ok,
                        ready
                        and (
                            leg.mends is None
                            or None not in units[i * size : (i + 1) * size]
                        ),
                    )
                    for i, ((leg_so_far, so_far, ready), (_, _, ok)) in (
                        enumerate(zip(state.marks, each))
                    )
                )
                after[State(units, left, jobs, marks)] += chance
        return after

    def _ways(self, leg, start, units) -> List[Tuple[float, tuple, bool]]:
        """The ways that a mission can go for a member: the chance of each,
        its units then, and whether the mission succeeds."""
        ends = np.cumsum([0.0, *(lasting for lasting, _ in leg.phases)])
        never, fails = len(leg.phases), []
        for life, new in zip(self.lives.values(), units):
            if new is None:
                fails.append([(-1, 1.0)])
                continue
            unit = life.aged(start - new)
            by_then = unit.fails(ends)
            fails.append([(never, float(unit.lasts(ends[-1])))])
            fails[-1] += enumerate(map(float, np.diff(by_then)))
        ways: Dict[Any, float] = defaultdict(float)
        for each in itertools.product(*fails):
            chance = np.prod([share for _, share in each])
            ok = all(
                works(
                    frozenset(
                        c for c, (when, _) in zip(self.lives, each) if when > j
                    )
                )
                for j, (_, works) in enumerate(leg.phases)
            )
            then = tuple(
                new if when == never else None
                for new, (when, _) in zip(units, each)
            )
            ways[then, ok] += float(chance)
        return [(chance, *way) for way, chance in ways.items() if chance]

    def _swapped(self, k, leg, now, state, chance):
        """The units and the stock left once what has failed is swapped, the
        places served in order."""
        units, left = list(state.units), list(state.left)
        for i, part in enumerate(self.part):
            if leg.spares and units[i] is None and left[part]:
                units[i], left[part] = now, left[part] - 1
                self.issued[part][k] += chance
        return tuple(units), tuple(left)

    def _mended(self, leg, now, units, jobs):
        """The units, and the repairs under way, once a window has ended:
        each member's jobs one at a time, the one under way first."""
        if leg.mends is None:
            return units, jobs
        units, size, under_way = list(units), len(self.lives), []
        for i, job in enumerate(jobs):
            mine = range(i * size, (i + 1) * size)
            todo = [j for j in mine if units[j] is None]
            takes = dict.fromkeys(todo, leg.mends)
            if job is not None and job[0] in takes:
                todo.sort(key=lambda j: j != job[0])
                takes[job[0]] = job[1]
            time, going_on = leg.window, None
            for j in todo:
                if takes[j] > time:
                    going_on = (j, takes[j] - time) if time > 0 else None
                    break
                units[j], time = now, time - takes[j]
            under_way.append(going_on)
        return tuple(units), tuple(under_way)

    def _ended(self, k, now, states) -> None:
        """Take a leg's results from the states it ends in."""
        for state, chance in states.items():
            for name, marks in zip(self.names, state.marks):
                self.leg[name][k] += chance * marks[0]
                self.through[name][k] += chance * marks[1]
                self.ready[name][k] += chance * marks[2]
            self.every_leg[k] += chance * all(m[0] for m in state.marks)
            self.every_through[k] += chance * all(m[1] for m in state.marks)
            for place, new in zip(self.places, state.units):
                if new is None:
                    self.failed[place][k] += chance
                else:
                    self.age[place][k] += chance * (now - new)
            for part, left in enumerate(state.left):
                self.held[part][k, left] += chance
        for place in self.places:
            self.age[place][k] /= 1 - self.failed[place][k] or np.nan
