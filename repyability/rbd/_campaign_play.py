"""A campaign's legs played out (see ``Campaign``): the one statement of
its rules, for many campaigns at once.

Each *place* (a member's component) holds a unit, known by two times on
the campaign's operating clock: when it was new (``fitted``, which is
before the campaign for the units it starts with) and when it fails
(``fails``). A unit has failed at ``t`` when ``fails <= t``; one failed
when the campaign starts fails at its start. Nothing feeds back: every
mission is flown whatever has failed, so the clock is the same for every
member and every campaign.

A leg that draws on the stock swaps before its first mission and after
each of its missions: each failed unit whose part is in stock gives way
to a new one, the places served in the order given (a member's
components in the campaign's order, the members in theirs). A mission
succeeds if each phase's diagram works at the phase's end.

A leg with a ``repair_time`` repairs between its missions, after each
one (and after its swap): each member has one crew, which in the window
to the next mission's start (``every`` less the mission's time) works
on its failed components one job at a time, the job left unfinished
from the window before first, then the others in the campaign's order;
each job takes ``repair_time`` of the window, and a repaired unit is
new. A job unfinished when the window closes leaves its unit failed for
the next mission and goes on in the next window; one unfinished at the
leg's end is dropped (the unit stays failed). Units do not age in a
window.

A new unit that is dead on arrival fails as it is fitted, and so gives
way at the next swap or repair after that.

The hand-off (one campaign whose failures are given) and the simulation
(many, their lives drawn) both play their legs here, so they keep the
same rules.
"""

from typing import Any, Callable, Dict, Hashable, List, NamedTuple, Tuple

import numpy as np

from repyability.utils.vectors import WITHIN

#: A place: a member and one of its components.
Place = Tuple[Hashable, Hashable]


class Fleet:
    """The units fitted and the stock in ``size`` campaigns, at ``now`` on
    the operating clock (and ``elapsed`` on the calendar's)."""

    def __init__(
        self,
        fails: Dict[Place, np.ndarray],
        fitted: Dict[Place, np.ndarray],
        stock: Dict[Hashable, np.ndarray],
        now: float = 0.0,
        elapsed: float = 0.0,
    ):
        self.fails, self.fitted, self.stock = fails, fitted, stock
        self.now, self.elapsed = float(now), float(elapsed)
        self.size = len(next(iter(fails.values())))

    def failed(self, place: Place) -> np.ndarray:
        """Whether the unit at ``place`` has failed by now, in each
        campaign (one that fails at this instant has: see
        ``vectors.WITHIN``)."""
        return self.fails[place] <= self.now * WITHIN

    def age(self, place: Place) -> np.ndarray:
        """The age of the unit at ``place`` now, or when it failed."""
        return np.minimum(self.fails[place], self.now) - self.fitted[place]


class LegRun(NamedTuple):
    """What happened in a leg, in each campaign."""

    #: By member: whether every mission of the leg succeeded.
    completed: Dict[Hashable, np.ndarray]
    #: By place: how many units failed there in the leg, those dead on
    #: arrival among the ones it fitted.
    failures: Dict[Place, np.ndarray]
    #: By part in stock: how many units the leg took.
    issued: Dict[Hashable, np.ndarray]
    #: By member: whether every repair window of the leg closed with no
    #: job left (True for a leg that does not repair).
    ready: Dict[Hashable, np.ndarray]
    #: By member: how many of the leg's missions succeeded.
    flown: Dict[Hashable, np.ndarray]


def play(
    leg: Any,
    fleet: Fleet,
    places: List[Place],
    part_of: Dict[Hashable, Hashable],
    renew: Callable[[Place, np.ndarray, float], np.ndarray],
) -> LegRun:
    """Play ``leg`` in every campaign of ``fleet``, which is brought to
    the leg's end in place. ``renew(place, which, now)`` gives the lives
    of the new units fitted at ``place`` at ``now`` in the campaigns
    ``which``."""
    size = fleet.size
    members = list(dict.fromkeys(member for member, _ in places))
    completed = {member: np.ones(size, dtype=bool) for member in members}
    failures = {place: np.zeros(size, dtype=int) for place in places}
    issued = {part: np.zeros(size, dtype=int) for part in fleet.stock}
    structures = [
        (float(hours), rbd._set_structure(), rbd._components())
        for _, hours, rbd in leg.phases
    ]
    always = np.full(size, np.inf)

    def fit(place: Place, which: np.ndarray) -> None:
        fleet.fitted[place][which] = fleet.now
        lives = renew(place, which, fleet.now)
        # One of any length fails after it is fitted, however short: only
        # one dead on arrival fails as it is.
        after = np.nextafter(fleet.now * WITHIN, np.inf)
        fails = np.maximum(fleet.now + lives, after)
        fleet.fails[place][which] = np.where(lives > 0.0, fails, fleet.now)
        failures[place][which] += fleet.failed(place)[which]

    def swap() -> None:
        for place in places:
            part = part_of[place[1]]
            if part not in fleet.stock:
                continue
            left = fleet.stock[part]
            which = np.flatnonzero(fleet.failed(place) & (left > 0))
            if not which.size:
                continue
            left[which] -= 1
            issued[part][which] += 1
            fit(place, which)

    ready = {member: np.ones(size, dtype=bool) for member in members}
    flown = {member: np.zeros(size, dtype=int) for member in members}
    # The time left of each place's job under way, NaN where none is.
    owed = {place: np.full(size, np.nan) for place in places}

    def repair() -> None:
        window = leg.every - leg.mission_time
        for member in members:
            budget = np.full(size, window)
            mine = [place for place in places if place[0] == member]
            for place in mine:
                # A job under way whose unit was swapped is over.
                owed[place][~fleet.failed(place)] = np.nan
            # The job under way first (one at most), then the others in
            # the campaign's order.
            for under_way in (True, False):
                for place in mine:
                    going = ~np.isnan(owed[place])
                    job = going if under_way else fleet.failed(place) & ~going
                    job &= budget > 0.0
                    need = np.where(going, owed[place], leg.repair_time)
                    done = job & (need <= budget)
                    cut = job & ~done
                    owed[place] = np.where(cut, need - budget, owed[place])
                    owed[place][done] = np.nan
                    budget = np.where(done, budget - need, budget)
                    budget[cut] = 0.0
                    which = np.flatnonzero(done)
                    if which.size:
                        fit(place, which)
            for place in mine:
                ready[member] &= ~fleet.failed(place)

    begun = fleet.now
    if leg.spares:
        swap()
    for k in range(leg.count):
        start = begun + k * leg.mission_time
        succeeded = {member: np.ones(size, dtype=bool) for member in members}
        end = start
        for hours, structure, nodes in structures:
            end += hours
            for member in members:
                lives = {
                    node: fleet.fails.get((member, node), always)
                    for node in nodes
                }
                succeeded[member] &= (
                    structure.lifetime(lives, size) > end * WITHIN
                )
        for member in members:
            completed[member] &= succeeded[member]
            flown[member] += succeeded[member]
        fleet.now = begun + (k + 1) * leg.mission_time
        for place in places:
            fails = fleet.fails[place]
            failures[place] += (fails > start * WITHIN) & fleet.failed(place)
        if leg.spares:
            swap()
        if leg.repair_time is not None:
            repair()
    fleet.elapsed += leg.elapsed
    return LegRun(completed, failures, issued, ready, flown)
