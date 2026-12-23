"""The parts a mission programme uses when every mission is flown (UC-152 of
the maintenance README), worked out without simulation.

**The missions a member flies are then known**: the members take turns, so
of ``M`` members the first flies missions 1, ``M + 1``, ``2 M + 1`` and so
on. Work on the ground is taken as over by a member's next mission.

**So each place (a member's component) is on its own.** Its unit flies the
member's missions one after another on its own running clock, and gives way
to a new one at the landing of the mission it fails in, at the landing a
task falls due at, or at a calendar task's time. A unit's chance of failing
in a mission, having got to it, is its life's over the mission's phases
(``_chances``: the ages at which it enters and leaves each, as the player of
a mission has them). That is all a renewal count needs: ``_counted``
carries the chance that the unit fitted now is the one fitted after so many
of the member's missions and that so many units have been used, from one
mission to the next. Each is a sum of products of chances, with nothing
subtracted, so a small one keeps its digits. What else could end a unit (a
failure that waits to be found, or a check of one that has yet to fly) is
refused (``require``).

**The rules are the simulation's** (``_programme_play``): a mission's parts
count in the period it is due in, a unit that fails in the mission a task
falls due at is one unit used, after a failure, and a calendar task due as
a member lands is done at its landing. A change to them goes into both;
``test_programme_exact.py`` checks one against the other.
"""

import math
from itertools import groupby
from typing import Any, Dict, Hashable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd._campaign_exact import _lost
from repyability.rbd._mission_settings import _carried, behaviour
from repyability.rbd._programme_play import SAME, Plan, Visit, instant

#: What a refusal points to.
_SIMULATE = "simulate() plays the programme and counts them."

#: Counts less likely than this are left out: together they are far below
#: what a chance of the counts kept can be told apart by.
_LEAST = 1e-30

#: The steps of a place's line: replaced on the ground on the calendar, a
#: mission, and one at whose landing a calendar task replaces the unit.
_GROUND, _MISSION, _LANDING = range(3)

#: A place's steps in turn, each with the period it counts in.
Steps = Tuple[Tuple[int, int], ...]


class Used(NamedTuple):
    """The units of a part used, by period, and over all of them."""

    #: The expected number after a failure, and by a task.
    failures: np.ndarray
    planned: np.ndarray
    #: The chance of each number used, 0, 1, 2, ..., in each period.
    counts: List[np.ndarray]
    #: The same over every period.
    total: np.ndarray


class _Unit(NamedTuple):
    """A unit's chances of getting through each of its missions from now
    on, having got to it, and of failing in it; and how many it flies
    before a task replaces it."""

    survives: np.ndarray
    fails: np.ndarray
    lasts: float


def _found_early(programme, node: Hashable) -> bool:
    """Whether a check may find a new unit of ``node`` dead on arrival
    before it has flown: one on the calendar, or one due as the programme
    starts."""
    life = programme._played._lives[node].at(0)
    if node in programme._chances or not np.ravel(life.ff(0.0))[0] > 0.0:
        return False
    new = [
        member
        for member, states in programme.fleet.items()
        if states[node].alive and states[node].age == 0.0
    ]
    return any(
        limit is None
        or any(programme._gone_by(task, m) + 1.0 > limit for m in new)
        for task, limit in zip(programme.tasks, programme._limits)
        if node in task.checks
    )


def require(programme) -> None:
    """Refuse a programme whose parts used turn on more than the missions
    flown: a block on standby runs when others fail, a failure that does
    not show waits for a check or a mission that fails, and a check on the
    ground may find a unit that is dead on arrival, and then the next."""
    if programme._standby:
        raise NotImplementedError(
            "The parts used by a mission with blocks on standby "
            f"({', '.join(repr(n) for n in programme._standby)}) turn on "
            "when each is called on, and are not worked out exactly: "
            + _SIMULATE
        )
    waiting = [
        node
        for node in programme.hidden
        if not any(
            node in task.checks and limit is not None and limit < 2.0
            for task, limit in zip(programme.tasks, programme._limits)
        )
    ]
    if waiting:
        raise NotImplementedError(
            "The parts used are worked out exactly where each failure is "
            "found as the member lands, and "
            f"{', '.join(repr(n) for n in waiting)} may stay failed unseen "
            "(hidden, with no task that checks it after every mission): "
            + _SIMULATE
        )
    early = [
        node for node in programme.hidden if _found_early(programme, node)
    ]
    if early:
        raise NotImplementedError(
            "The parts used are worked out exactly where a unit is replaced "
            "only after a mission or by a task, and a check between missions "
            f"may find a new one of {', '.join(repr(n) for n in early)} dead "
            "on arrival (f0), and then the one fitted in its place. Leave it "
            "out of that check (the one after every mission finds what fails "
            "in one), or " + _SIMULATE
        )


def _chances(
    programme, node: Hashable, age: float, count: int
) -> Tuple[np.ndarray, np.ndarray]:
    """The probabilities that a unit of ``node``, ``age`` old and working
    as the first of ``count`` missions starts, gets through each, having got
    to it, and that it fails in it. One of 0 is new: it may be dead on
    arrival as a phase first runs it, unless that one guarantees it."""
    p = programme._chances.get(node)
    if p is not None:
        return np.full(count, 1.0 - p), np.full(count, p)
    played = programme._played
    life, phases = played._lives[node], played.phases
    fresh = age == 0.0
    survives, fails = np.ones(count), np.zeros(count)
    enters = age + programme._added[node] * np.arange(count)
    start = 0.0
    for j, (phase, setting) in enumerate(zip(phases, played._settings)):
        first, last = life.clock.span(j, start, phase.end)
        leaves, model = enters + (last - first), life.at(j)
        spends = behaviour(setting.setting(node)).spends
        if spends and life.clock.used(j):
            with np.errstate(all="ignore"):
                before = np.ravel(model.sf(enters)).astype(float)
                p_now = np.ravel(model.sf(leaves)).astype(float) / before
                q_now = _lost(model, enters, leaves) / before
            gone = ~(before > 0.0)
            p_now[gone], q_now[gone] = 0.0, 1.0
            if fresh:
                dead = float(np.ravel(model.ff(0.0))[0])
                q_now[0] = dead + (1.0 - dead) * q_now[0]
                p_now[0] *= 1.0 - dead
            fails += survives * q_now
            survives = survives * p_now
        fresh &= not life.clock.used(j)
        enters = _carried(model, life.at((j + 1) % len(phases)), leaves)
        start = phase.end
    return survives, fails


def _counted(
    new: _Unit, first: Optional[_Unit], steps: Steps, periods: int
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """A place's expected failures and planned replacements in each of
    ``periods``, and the chance of each number of units used in it, over
    its ``steps``. It starts with the unit ``first``, or, failed at the
    start (None), with a new one that a failure used."""
    missions = sum(kind != _GROUND for _, kind in steps)
    failures, planned = np.zeros(periods), np.zeros(periods)
    counts = [np.ones(1) for _ in range(periods)]
    # The chance that the unit fitted now is the first (row 0) or the one
    # fitted after ``b`` missions (row 1 + b), and of each number of units
    # used in the period so far.
    chances = np.zeros((missions + 2, 8))
    chances[0, 0] = 1.0
    flown = 0

    def renew(which: np.ndarray) -> None:
        """New units after ``flown`` missions, where the units used come to
        each number with the chances ``which``."""
        nonlocal chances
        size = chances.shape[1]
        if which[-1] > _LEAST:
            chances = np.hstack([chances, np.zeros(chances.shape)])
        else:
            size -= 1
        chances[1 + flown, 1 : size + 1] += which[:size]

    if first is None:
        failures[0] = 1.0
    elif first.lasts <= 0:
        planned[0] = 1.0
    if first is None or first.lasts <= 0:
        chances[0, 0] = 0.0
        renew(np.eye(1, chances.shape[1])[0])
        counts[0] = chances.sum(axis=0)
    for period, at in groupby(steps, key=lambda step: step[0]):
        if period:
            chances[:, 0] = chances.sum(axis=1)
            chances[:, 1:] = 0.0
        for _, kind in at:
            if kind == _GROUND:
                swapped = chances.sum(axis=0)
                chances[:] = 0.0
                planned[period] += swapped.sum()
                renew(swapped)
                continue
            now = slice(0, flown + 2)
            fails = np.append(0.0, new.fails[flown::-1])
            survives = np.append(0.0, new.survives[flown::-1])
            if first is not None:
                fails[0] = first.fails[flown]
                survives[0] = first.survives[flown]
            used = fails @ chances[now]
            failures[period] += used.sum()
            chances[now] *= survives[:, None]
            flown += 1
            due = []
            if kind == _LANDING:
                due = [slice(None)]
            else:
                if first is not None and flown == first.lasts:
                    due.append(slice(0, 1))
                if flown >= new.lasts:
                    row = 1 + flown - int(new.lasts)
                    due.append(slice(row, row + 1))
            for rows in due:
                swapped = chances[rows].sum(axis=0)
                chances[rows] = 0.0
                planned[period] += swapped.sum()
                used = used + swapped
            renew(used)
        counts[period] = chances.sum(axis=0)
    return failures, planned, counts


def _lasts(programme, node: Hashable, age: float) -> float:
    """How many more missions a unit of ``node`` that is ``age`` old flies
    before a task replaces it, by the missions or the hours it has
    flown."""
    limits = [
        limit
        for task, limit in zip(programme.tasks, programme._limits)
        if limit is not None and node in task.replaces
    ]
    if not limits:
        return math.inf
    left = min(limits) - programme._flown_by(node, age)
    return float(max(math.floor(left), 0))


class _Turn(NamedTuple):
    """A member's missions when every one is flown."""

    due: np.ndarray
    lands: np.ndarray
    period: np.ndarray


def _turns(programme, plan: Plan) -> List[_Turn]:
    """Each member's missions, in turn; a ``ValueError`` if one is due to
    fly before it is back from its last and turned round."""
    members = list(programme.fleet)
    out = []
    for number, member in enumerate(members):
        due = plan.due[number :: len(members)]
        lands = np.array(
            [instant(t + programme._played.duration) for t in due]
        )
        ready = lands[:-1] + programme.turnaround
        late = np.flatnonzero(due[1:] * (1.0 + SAME) < ready)
        if late.size:
            at = int(late[0])
            raise ValueError(
                f"The fleet cannot fly every mission, whatever fails: member "
                f"{member!r} is due to fly at {due[at]:g} and again at "
                f"{due[at + 1]:g}, and is ready for it only at "
                f"{ready[at]:g}. Give more members (fleet) or fewer missions "
                "(demand), or simulate() the programme as it is."
            )
        out.append(_Turn(due, lands, plan.period[number :: len(members)]))
    return out


def _steps(
    programme, visits: List[Visit], turn: _Turn, node
) -> Tuple[bool, Steps]:
    """What happens in turn at ``node`` of a member with the calendar
    tasks ``visits``; and whether one replaces the unit it starts with
    before anything else (with what else is done at the start: a unit that
    has failed by then is one unit used)."""
    kinds = [_MISSION] * len(turn.due)
    before: Dict[int, List[Tuple[int, int]]] = {}
    at_start = False
    for t, period, _, tasks in visits:
        if not any(node in programme.tasks[k].replaces for k in tasks):
            continue
        if t == 0.0:
            at_start = True
            continue
        last = int(np.searchsorted(turn.due, t, side="left")) - 1
        if last >= 0 and t <= turn.lands[last]:
            kinds[last] = _LANDING
        else:
            before.setdefault(last + 1, []).append((period, _GROUND))
    out: List[Tuple[int, int]] = []
    for k, (period, kind) in enumerate(zip(turn.period.tolist(), kinds)):
        out += before.get(k, [])
        out.append((period, kind))
    return at_start, tuple(out + before.get(len(kinds), []))


def spares_used(programme, plan: Plan) -> Dict[Hashable, Used]:
    """The units of each part used in each period of ``plan`` when
    every mission is flown, over the fleet."""
    require(programme)
    turns = _turns(programme, plan)
    visits: List[List[Visit]] = [[] for _ in turns]
    for visit in plan.visits:
        visits[visit.member].append(visit)
    periods = len(plan.ends)
    out: Dict[Hashable, Used] = {}
    for node in programme.components:
        most = max(len(turn.due) for turn in turns)
        new = _Unit(
            *_chances(programme, node, 0.0, most), _lasts(programme, node, 0.0)
        )
        known: Dict[Any, Used] = {}
        for turn, theirs, states in zip(
            turns, visits, programme.fleet.values()
        ):
            unit = states[node]
            at_start, steps = _steps(programme, theirs, turn, node)
            key = unit.age, unit.alive, at_start, steps
            if key not in known:
                first = None
                if unit.alive:
                    flies = _lasts(programme, node, unit.age)
                    first = _Unit(
                        *_chances(programme, node, unit.age, most),
                        0 if at_start else flies,
                    )
                by_period = _counted(new, first, steps, periods)
                if periods == 1:
                    total = by_period[2][0]
                else:
                    joined = tuple((0, kind) for _, kind in steps)
                    total = _counted(new, first, joined, 1)[2][0]
                known[key] = Used(*by_period, total)
            part = programme.parts[node]
            out[part] = (
                together(out[part], known[key]) if part in out else known[key]
            )
    return out


def together(one: Used, other: Used) -> Used:
    """Two places' units used, added up."""
    return Used(
        one.failures + other.failures,
        one.planned + other.planned,
        [_sum(a, b) for a, b in zip(one.counts, other.counts)],
        _sum(one.total, other.total),
    )


def _sum(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The chance of each total of two independent counts."""
    out = np.convolve(one, other)
    kept = np.flatnonzero(out > _LEAST)
    return out[: int(kept[-1]) + 1]
