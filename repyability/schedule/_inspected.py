"""A part inspected for a warning on a task's dates, for
``failures_by_period`` (UC-104): where the inspections are on the part's
clock, and which period of the forecast each is in.

The part's clock does not say which: a pump that stands on Sundays reads
the same all through the last Sunday of a month as when the next month
starts. An inspection is in the period of its date, wherever the clock
stands, and its warning's change is worth what its date makes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np

from repyability.maintenance._inspection_counts import InspectionRounds
from repyability.maintenance._inspection_window import (
    _failed_by,
    _inspected,
    _Solved,
)

from . import _discount
from ._does import (
    INSPECTED,
    Inspects,
    done_instants,
    on_the_clock,
    once_an_instant,
)


@dataclass(frozen=True)
class DatedRounds(InspectionRounds):
    """The inspections of a part a task makes in a forecast's periods."""

    # The period each inspection is in, and its discount factor.
    periods: np.ndarray = field(kw_only=True)
    worth: np.ndarray = field(kw_only=True)

    def _before(self, edges: np.ndarray) -> np.ndarray:
        # The windows are the forecast's periods, every one.
        return np.searchsorted(self.periods, np.arange(edges.size))

    def _factors(self, factor) -> np.ndarray:
        return self.worth

    def solved(self, part, age: float, window: float) -> _Solved:
        """The part's expected failures by any time in the ``window`` of
        its clock, and the chance each inspection finds its warning."""
        return _inspected(*self._model(part, age, window))

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
        """The chance the part fails at least once by each of ``ends``."""
        return _failed_by(*self._model(part, age, float(ends[-1])), ends)

    def _model(
        self, part, age: float, window: float
    ) -> Tuple[Any, float, np.ndarray, float, float, float]:
        return (
            part.reliability,
            age,
            np.array(self.times),
            window,
            float(self.pf_interval),
            float(self.detection_probability),
        )


def dated_rounds(
    does: Inspects,
    task,
    usage,
    unit: str,
    ends: np.ndarray,
    seconds: np.ndarray,
    discount: Optional[float],
    notes: List[str],
) -> DatedRounds:
    """The inspections ``task`` makes of the part of ``does`` in the
    periods that end at ``ends`` on the part's clock (in ``unit``),
    ``seconds`` from the forecast's start."""
    _, _, done_s = done_instants(task, usage, notes)
    periods = np.searchsorted(seconds, done_s, side="right")
    periods = np.minimum(periods, ends.size - 1)
    # Within its period on the clock too, to the last bit.
    starts = np.concatenate([[0.0], ends[:-1]])
    times = on_the_clock(usage, unit, done_s)
    times = np.clip(times, starts[periods], ends[periods])
    times, first = once_an_instant(times, float(ends[-1]))
    years = done_s[first] / 3600.0 / _discount.HOURS_A_YEAR
    notes.extend(INSPECTED)
    notes.append(
        "Each change on a warning is in the period its inspection is dated "
        "in. The inspections' own cost is the task's, not the part's, and is "
        "in none of these costs (work_by_period adds it up)."
    )
    return DatedRounds(
        tuple(times),
        pf_interval=does.pf_interval,
        detection_probability=does.detection_probability,
        found_cost=does.found_cost,
        periods=periods[first],
        worth=_discount.factor(discount or 0.0, years),
    )
