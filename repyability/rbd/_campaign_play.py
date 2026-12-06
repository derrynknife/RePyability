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

The hand-off (one campaign whose failures are given) and the simulation
(many, their lives drawn) both play their legs here, so they keep the
same rules.
"""

from typing import Any, Callable, Dict, Hashable, List, NamedTuple, Tuple

import numpy as np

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
        campaign."""
        return self.fails[place] <= self.now

    def age(self, place: Place) -> np.ndarray:
        """The age of the unit at ``place`` now, or when it failed."""
        return np.minimum(self.fails[place], self.now) - self.fitted[place]


class LegRun(NamedTuple):
    """What happened in a leg, in each campaign."""

    #: By member: whether every mission of the leg succeeded.
    completed: Dict[Hashable, np.ndarray]
    #: By place: how many units failed there in the leg.
    failures: Dict[Place, np.ndarray]
    #: By part in stock: how many units the leg took.
    issued: Dict[Hashable, np.ndarray]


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
            fleet.fitted[place][which] = fleet.now
            fleet.fails[place][which] = fleet.now + renew(
                place, which, fleet.now
            )

    begun = fleet.now
    if leg.spares:
        swap()
    for k in range(leg.count):
        start = begun + k * leg.mission_time
        end = start
        for hours, structure, nodes in structures:
            end += hours
            for member in members:
                lives = {
                    node: fleet.fails.get((member, node), always)
                    for node in nodes
                }
                completed[member] &= structure.lifetime(lives, size) > end
        fleet.now = begun + (k + 1) * leg.mission_time
        for place in places:
            fails = fleet.fails[place]
            failures[place] += (fails > start) & (fails <= fleet.now)
        if leg.spares:
            swap()
    fleet.elapsed += leg.elapsed
    return LegRun(completed, failures, issued)
