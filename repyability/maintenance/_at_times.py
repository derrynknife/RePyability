"""What is done to a part at given times from now: its planned
replacements (``ReplacementsAt``), its inspections for a warning
(``_inspection_counts.InspectionRounds``) or services that take some of its
age away (``_serviced_counts.ServicesAt``).

**At a window's edge** one is in the window that starts there, as every
event is. On dates that is not enough: one on the last day of a month the
part does not run that day is at the time on its clock at which the next
month starts, and it is the month's that its date is in. So each says how
many of its times come before each edge (``_before``), and what money at
each is worth (``_factors``), and the calendar's
(``schedule._on_dates``) say both by date.
"""

from dataclasses import dataclass, field
from typing import Callable, ClassVar, NamedTuple, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AtTimes:
    """Work on a part at given times from now, in order."""

    times: Tuple[float, ...]

    #: The policy the part is then on, as its results name it.
    _POLICY: ClassVar[str]
    #: What is wrong with times it cannot take, and with another policy.
    _TIMES: ClassVar[str]
    _ALONE: ClassVar[str]

    def __post_init__(self) -> None:
        try:
            times = np.atleast_1d(np.asarray(self.times, dtype=float))
        except (TypeError, ValueError):
            times = np.array([np.nan])
        if not (
            times.ndim == 1
            and np.all(np.isfinite(times))
            and np.all(times >= 0.0)
            and self._in_order(np.diff(times))
        ):
            raise ValueError(f"{self._TIMES}; got {self.times!r}.")
        object.__setattr__(self, "times", tuple(times.tolist()))

    @staticmethod
    def _in_order(gaps: np.ndarray) -> bool:
        return bool(np.all(gaps >= 0.0))

    def _before(self, edges: np.ndarray) -> np.ndarray:
        """How many of the times come before each of the windows'
        ``edges``."""
        return np.searchsorted(self.times, edges, side="left")

    def _factors(self, factor: Callable) -> np.ndarray:
        """The discount factor at each of the times, ``factor`` giving
        that at a time on the part's clock."""
        return factor(np.array(self.times))

    def _bends(self) -> np.ndarray:
        """When the rate the part fails at changes for what is done, but as
        it wears: at each of the times."""
        return np.array(self.times)

    def _price(self, part) -> Optional[float]:
        """What a replacement at one of the times costs (None where nothing
        is replaced then)."""
        raise NotImplementedError


class Expected(NamedTuple):
    """What is expected of a part (as ``_inspection_window._Solved`` says it
    of an inspected one): its failures by any time, its replacements at each
    of the times, and how far the failures can be out anywhere."""

    failures: Callable[[np.ndarray], np.ndarray]
    found: np.ndarray
    error: float
    #: The failures in each stretch, from the start, ending at one of the
    #: times, in order: a small number after a large one keeps its digits.
    in_each: Callable[[np.ndarray], np.ndarray]

    def cost_errors(self, failed: float, found: float) -> Tuple[float, float]:
        return failed * self.error, failed * self.error


@dataclass(frozen=True)
class ReplacementsAt(AtTimes):
    """Planned replacements at given times, whatever the part's age: block
    replacement at times that need not be even."""

    #: What each costs; None, the part's planned cost.
    cost: Optional[float] = field(default=None, kw_only=True)

    _POLICY = "block replacement"
    _TIMES = (
        "replace_at must be the planned replacements' times from now, in "
        "order, each at least 0"
    )
    _ALONE = (
        "replace_at= says when the part is replaced: give no every, resets, "
        "since_renewal or calendar with it."
    )

    def _price(self, part) -> float:
        if self.cost is not None:
            return self.cost
        price = getattr(part, "cp", None)
        if price is None:
            raise ValueError(
                "Planned replacements at replace_at= need the part's "
                "planned_cost: give NonRepairable(..., planned_cost=...)."
            )
        return float(price)


def in_windows(before: np.ndarray) -> np.ndarray:
    """Which window each of the times is in, from how many come
    ``before`` each of the windows' edges."""
    return np.searchsorted(before, np.arange(before[-1]), side="right") - 1


def at_times(rounds, replace_at) -> Optional[AtTimes]:
    """What ``rounds=`` or ``replace_at=`` asks for; None for neither."""
    from repyability.maintenance._inspection_counts import InspectionRounds

    if rounds is None:
        return None if replace_at is None else ReplacementsAt(replace_at)
    if replace_at is not None:
        raise ValueError(
            "Give rounds= (the part is replaced when an inspection finds "
            "its warning) or replace_at= (whatever its state), not both."
        )
    if not isinstance(rounds, InspectionRounds):
        raise TypeError(
            "rounds must be InspectionRounds(times, pf_interval=...), the "
            f"part's inspections for a warning; got {rounds!r}."
        )
    return rounds
