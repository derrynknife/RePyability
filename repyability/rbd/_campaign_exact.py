"""A campaign's exact values (see ``Campaign``, and UC-77 of the
maintenance README), where nothing that is worked out feeds back.

*Completion, where nothing is swapped.* A component then fails once, so
every occurrence of a phase works at its end if its last does, and a leg
of ``n`` missions of ``T`` is its last mission with ``(n - 1) T`` before
it. The legs so written, one after another, are one ``PhasedMission``,
each component's life taken from its age (``FromAge``; a new one's is its
model's, and may be dead on arrival), which works them out as it does any
mission. The members are independent.

*Failures, states and stock, a place at a time.* The missions are flown
whatever fails, so a place (a member's component) whose part is fitted
nowhere else, or is never swapped, depends on nothing but itself. Its
unit is the one the campaign started with or one fitted at a swap, and
the chances of each, with the stock left, are carried from mission to
mission (``_line``): sums of the life's values at the missions' ends.
Where a leg repairs and no repair can overrun its window, every failed
unit is new again by the next mission, the place's own affair too. A new
unit that is dead on arrival has failed as it is fitted.
These follow the rules ``_campaign_play.play`` states (when a leg swaps,
and that a swap takes one of the part while there is one): a change to
those goes into ``_line`` too, and ``test_campaign_exact.py`` checks it
against ``play``'s simulation.
"""

import math
from typing import (
    Any,
    Dict,
    Generator,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
    cast,
)

import numpy as np

from repyability.rbd._campaign_play import Place
from repyability.rbd.helper_classes import PerfectUnreliability


def _between(ff_from, ff_by, sf_from, sf_by) -> np.ndarray:
    """The probability that a new unit fails between two ages, from its
    chances of having failed and of working at each: a difference of the
    first while it is more likely to work than not at the earlier, else of
    the second, so that it keeps its digits either way."""
    with np.errstate(all="ignore"):
        gone = np.where(ff_from < 0.5, ff_by - ff_from, sf_from - sf_by)
    return np.clip(gone, 0.0, None)


def _lost(model: Any, age, later) -> np.ndarray:
    """The probability that a new unit of ``model`` fails between the
    ages ``age`` and ``later`` (arrays alike; see ``_between``)."""
    with np.errstate(all="ignore"):
        chances = (
            np.asarray(chance(at), dtype=float)
            for chance in (model.ff, model.sf)
            for at in (age, later)
        )
        return _between(*chances)


class FromAge:
    """A life from an age: what is left of ``model`` to a unit ``age``
    old and working, as a model with a life's functions."""

    def __init__(self, model: Any, age: float):
        self.model, self.age = model, float(age)
        self._alive = float(np.ravel(model.sf(self.age))[0])
        self._gone = float(np.ravel(model.ff(self.age))[0])

    def sf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if not self._alive > 0.0:
            return np.zeros(x.shape)
        return np.clip(np.asarray(self.model.sf(self.age + x)), 0.0, None) / (
            self._alive
        )

    def ff(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if not self._alive > 0.0:
            return np.ones(x.shape)
        gone = _lost(self.model, np.full(x.shape, self.age), self.age + x)
        return np.clip(gone / self._alive, 0.0, 1.0)

    def __repr__(self) -> str:
        return f"FromAge({self.model!r}, age={self.age:g})"


class Mixed:
    """A unit's life from a mission's start, as a model with a life's
    functions: the unit fitted is one of several ``ages`` (working) with
    the chances ``weights``, or has failed already (the rest)."""

    def __init__(self, model: Any, ages: np.ndarray, weights: np.ndarray):
        with np.errstate(all="ignore"):
            alive = np.ravel(model.sf(ages)).astype(float)
            gone = np.ravel(model.ff(ages)).astype(float)
        keep = (weights > 0.0) & (alive > 0.0)
        self.model = model
        self.ages, self.weights = ages[keep], weights[keep]
        self._alive, self._gone = alive[keep], gone[keep]
        self.down = max(1.0 - float(self.weights.sum()), 0.0)
        self._asked: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def _at(self, x) -> Tuple[np.ndarray, np.ndarray]:
        """The chances that it works and has failed at each of ``x``, kept
        for the last ``x``: a mission asks for both."""
        x = np.asarray(x, dtype=float)
        if self._asked is not None and np.array_equal(x, self._asked[0]):
            return self._asked[1:]
        at = self.ages[:, None] + np.ravel(x)[None, :]
        with np.errstate(all="ignore"):
            sf = np.asarray(self.model.sf(at), dtype=float).reshape(at.shape)
            ff = np.asarray(self.model.ff(at), dtype=float).reshape(at.shape)
        gone = _between(self._gone[:, None], ff, self._alive[:, None], sf)
        share = (self.weights / self._alive)[:, None]
        works = (share * np.clip(sf, 0.0, None)).sum(axis=0)
        fails = self.down + (share * gone).sum(axis=0)
        self._asked = x.copy(), works.reshape(x.shape), fails.reshape(x.shape)
        return self._asked[1:]

    def sf(self, x) -> np.ndarray:
        return np.clip(self._at(x)[0], 0.0, 1.0)

    def ff(self, x) -> np.ndarray:
        return np.clip(self._at(x)[1], 0.0, 1.0)

    def __repr__(self) -> str:
        return f"Mixed({self.model!r}, {self.ages.size} ages)"


def _missions(campaign, member: Hashable) -> Dict[int, Any]:
    """Each of the legs' diagrams (by ``id``) with the member's
    components' lives from their ages, a failed one never working."""
    lives = {}
    for node, unit in campaign.members[member].items():
        model = campaign.components[node]
        if not unit.alive:
            model = PerfectUnreliability
        elif unit.age > 0.0:
            model = FromAge(model, unit.age)
        lives[node] = model
    return _with_lives(campaign, lives)


def _with_lives(
    campaign, lives: Dict[Hashable, Any], legs: Optional[List[Any]] = None
) -> Dict[int, Any]:
    """Each of the diagrams of ``legs`` (by default the campaign's) by
    ``id``, with its components' lives ``lives``."""
    made: Dict[int, Any] = {}
    for leg in campaign.legs if legs is None else legs:
        for _, _, rbd in leg.phases:
            if id(rbd) not in made:
                made[id(rbd)] = rbd._with_lives(lives)
    return made


def _last_missions(leg, index: int, before: float, made: Dict[int, Any]):
    """The leg as the phases of its last mission, the first with the
    operating time ``before`` it and the leg's earlier missions' added."""
    phases = []
    lead = before + (leg.count - 1) * leg.mission_time
    for name, hours, rbd in leg.phases:
        phases.append(((index, name), lead + hours, made[id(rbd)]))
        lead = 0.0
    return phases


def completion(campaign) -> Tuple[Dict, Dict]:
    """For each member, the chance that every mission of each leg
    succeeds, and that every mission up to each leg's end does."""
    from repyability.rbd.phased_mission import PhasedMission

    own: Dict[Hashable, np.ndarray] = {}
    through: Dict[Hashable, np.ndarray] = {}
    for member in campaign.members:
        made = _missions(campaign, member)
        whole = PhasedMission(
            [
                phase
                for index, leg in enumerate(campaign.legs)
                for phase in _last_missions(leg, index, 0.0, made)
            ]
        )
        failing = whole.phase_failure_probabilities()
        by_leg = np.zeros(len(campaign.legs))
        for phase, chance in failing.items():
            # A phase is named by its leg's number, then its own name.
            by_leg[cast(tuple, phase)[0]] += chance
        through[member] = np.clip(1.0 - np.cumsum(by_leg), 0.0, 1.0)
        alone = [through[member][0]]
        before = 0.0
        for index, leg in enumerate(campaign.legs):
            if index:
                mission = PhasedMission(
                    _last_missions(leg, index, before, made)
                )
                alone.append(mission.reliability())
            before += leg.operating_time
        own[member] = np.array(alone, dtype=float)
    return own, through


class Line(NamedTuple):
    """A place's values, each by leg (see ``_line``)."""

    #: The expected failures in the leg, units dead on arrival among
    #: those fitted in it.
    failures: np.ndarray
    #: The expected units taken from the stock in the leg.
    issued: np.ndarray
    #: The chance the place is failed at the leg's end.
    failed: np.ndarray
    #: The mean age of the unit fitted at the leg's end, if it works.
    age: np.ndarray
    #: The chance of each count of the part left at the leg's end, by
    #: leg then count.
    stock: np.ndarray


def _line(campaign, place: Place, stock: int) -> Line:
    """A place's values where it depends on nothing else: its part's
    ``stock`` is its own (or is 0)."""
    walk = _walk(campaign, place, stock)
    while True:
        try:
            next(walk)
        except StopIteration as done:
            return done.value


def _walk(
    campaign, place: Place, stock: int
) -> Generator[Tuple[np.ndarray, np.ndarray], None, Line]:
    """``_line`` mission by mission: at each mission's start it yields
    the ages the unit fitted may have, working, and the chance of each
    (the rest is the chance it has failed), and at the end it returns
    the place's values. One mission's state at a time is kept, so a
    caller that walks the places together (``missions``) keeps memory
    linear in the missions."""
    member, node = place
    model = campaign.components[node]
    start = campaign.members[member][node]
    legs = campaign.legs
    # The operating time at each mission's start, and at the end.
    times = [0.0]
    for leg in legs:
        begun = times[-1]
        times += [begun + (k + 1) * leg.mission_time for k in range(leg.count)]
    slots = len(times) - 1
    count = len(legs)
    failures, issued = np.zeros(count), np.zeros(count)
    # working[o, s]: the unit fitted at boundary o (the last row: the one
    # the campaign started with) works, with s of the part left.
    working = np.zeros((slots + 2, stock + 1))
    down = np.zeros(stock + 1)
    born = np.array(times + [-start.age])
    dead = float(np.ravel(model.ff(0.0))[0])

    def fit(index: int, boundary: int, units: np.ndarray) -> None:
        """New units fitted in leg ``index``, a chance for each count of
        the part left: those dead on arrival have failed."""
        working[boundary] += units * (1.0 - dead)
        down[:] += units * dead
        failures[index] += float(units.sum()) * dead

    def swap(index: int, boundary: int) -> None:
        units = np.append(down[1:], 0.0)
        down[1:] = 0.0
        issued[index] += float(units.sum())
        fit(index, boundary, units)

    def repair(index: int, boundary: int) -> None:
        # Every repair is done in its window (see ``alone``).
        units = down.copy()
        down[:] = 0.0
        fit(index, boundary, units)

    def fly(index: int, boundary: int) -> None:
        """The mission from ``boundary``."""
        # A unit not fitted yet (no chance of it) is taken as new.
        ages = np.maximum(times[boundary] - born, 0.0)
        with np.errstate(all="ignore"):
            alive = np.ravel(model.sf(ages)).astype(float)
            gone = np.ravel(
                _lost(
                    model,
                    ages,
                    ages + (times[boundary + 1] - times[boundary]),
                )
            )
            chance = np.where(alive > 0.0, gone / alive, 1.0)
        chance = np.clip(chance, 0.0, 1.0)[:, None]
        failing = working * chance
        working[:] = working - failing
        down[:] = down + failing.sum(axis=0)
        failures[index] += float(failing.sum())

    begins = np.zeros(stock + 1)
    begins[stock] = 1.0
    if not start.alive:
        down[:] = begins
    elif start.age > 0.0:
        working[-1] = begins
    else:
        fit(0, -1, begins)
    failed, age = np.zeros(count), np.full(count, math.nan)
    left = np.zeros((count, stock + 1))
    boundary = 0
    for index, leg in enumerate(legs):
        if leg.spares:
            swap(index, boundary)
        for _ in range(leg.count):
            held = working.sum(axis=1)
            kept = held > 0.0
            yield np.maximum(times[boundary] - born, 0.0)[kept], held[kept]
            fly(index, boundary)
            boundary += 1
            if leg.spares:
                swap(index, boundary)
            if leg.repair_time is not None:
                repair(index, boundary)
        failed[index] = down.sum()
        up = working.sum()
        if up > 0.0:
            ages = times[boundary] - born
            age[index] = float((working.sum(axis=1) * ages).sum() / up)
        left[index] = working.sum(axis=0) + down
    return Line(failures, issued, failed, age, left)


def missions(campaign) -> Dict[Hashable, np.ndarray]:
    """For each member, the expected missions of each leg that succeed:
    the sum of each mission's chance, from each place's unit at the
    mission's start (``_walk``, the places walked together, one mission
    at a time), the places independent."""
    from repyability.rbd.phased_mission import PhasedMission

    swapped = any(leg.spares for leg in campaign.legs)
    out: Dict[Hashable, np.ndarray] = {}
    for member in campaign.members:
        walks = {
            node: _walk(
                campaign,
                (member, node),
                campaign.stock[campaign.parts[node]] if swapped else 0,
            )
            for node in campaign.components
        }
        by_leg = np.zeros(len(campaign.legs))
        for index, leg in enumerate(campaign.legs):
            for _ in range(leg.count):
                lives = {
                    node: Mixed(campaign.components[node], *next(walk))
                    for node, walk in walks.items()
                }
                made = _with_lives(campaign, lives, [leg])
                mission = PhasedMission(
                    [
                        (name, hours, made[id(rbd)])
                        for name, hours, rbd in leg.phases
                    ]
                )
                by_leg[index] += mission.reliability()
        out[member] = by_leg
    return out


def alone(campaign) -> Optional[str]:
    """Why the campaign's places cannot each be worked out alone (a part
    in stock that a leg swaps is fitted at several places, or a leg's
    repairs can overrun their window, so that a member's components wait
    for each other), or None."""
    jobs = len(campaign.components)
    for leg in campaign.legs:
        if leg.repair_time is None:
            continue
        window = leg.every - leg.mission_time
        # Every component failed at once, its jobs taken from the window
        # one after another, as ``play`` takes them (so that rounding
        # decides alike in both).
        budget, fits = window, True
        for _ in range(jobs):
            if not leg.repair_time <= budget:
                fits = False
                break
            budget -= leg.repair_time
        if not fits:
            return (
                f"the repairs of leg {leg.name!r} can overrun their window "
                f"({jobs} components at {leg.repair_time:g} each, "
                f"{window:g} between missions), so a member's components "
                "wait for each other"
            )
    if not any(leg.spares for leg in campaign.legs):
        return None
    shared: List[str] = []
    for part, held in campaign.stock.items():
        fitted = [node for node, of in campaign.parts.items() if of == part]
        places = len(fitted) * len(campaign.members)
        if held and places > 1:
            shared.append(f"{part!r} ({places} places)")
    if not shared:
        return None
    return (
        "a part in stock is fitted at several places, which then draw on "
        "one stock and depend on each other: " + ", ".join(shared)
    )


def lines(campaign) -> Dict[Place, Line]:
    """Each place's values (see ``Line``), each worked out alone."""
    swapped = any(leg.spares for leg in campaign.legs)
    return {
        place: _line(
            campaign,
            place,
            campaign.stock[campaign.parts[place[1]]] if swapped else 0,
        )
        for place in campaign._places
    }
