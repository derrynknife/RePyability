"""What a task does to a part on its dates, for ``failures_by_period``: it
inspects the part for a warning (``DatedRounds``, UC-104) or puts a new
one in (``DatedReplacements``, UC-105). Here is where the task's dates are
on the part's clock, and which period of the forecast each is in.

The part's clock does not say which: a pump that stands on Sundays reads
the same all through the last Sunday of a month as when the next month
starts. What is done is in the period of its date, wherever the clock
stands, and its cost is worth what its date makes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, NamedTuple, Optional, Tuple, Union

import numpy as np

from repyability.maintenance._at_times import AtTimes, ReplacementsAt
from repyability.maintenance._inspection_counts import InspectionRounds
from repyability.maintenance._inspection_window import _failed_by, _inspected

from . import _discount
from ._does import (
    INSPECTED,
    REPLACED,
    Inspects,
    Replaces,
    done_instants,
    on_the_clock,
    once_an_instant,
    one_price,
)


@dataclass(frozen=True)
class _Dated(AtTimes):
    """What a task does to a part in a forecast's periods."""

    # The period each time is in, and its discount factor.
    periods: np.ndarray = field(kw_only=True)
    worth: np.ndarray = field(kw_only=True)

    def _before(self, edges: np.ndarray) -> np.ndarray:
        # The windows are the forecast's periods, every one.
        return np.searchsorted(self.periods, np.arange(edges.size))

    def _factors(self, factor) -> np.ndarray:
        return self.worth

    def expected(self, part, age: float, window: float):
        """What is expected of the part in the ``window`` of its clock: its
        ``failures`` by any time, the replacements at each of the times
        (``found``), and how far what they cost can be out
        (``cost_errors``)."""
        raise NotImplementedError

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
        """The chance the part fails at least once by each of ``ends``."""
        raise NotImplementedError


@dataclass(frozen=True)
class DatedRounds(_Dated, InspectionRounds):
    """The inspections of a part a task makes in a forecast's periods."""

    def expected(self, part, age: float, window: float):
        return _inspected(*self._model(part, age, window))

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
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


@dataclass(frozen=True)
class DatedReplacements(_Dated, ReplacementsAt):
    """The replacements of a part a task makes in a forecast's periods."""

    _ALONE = (
        "The task says when the part is replaced: give no every, resets, "
        "since_renewal or calendar with it."
    )

    def expected(self, part, age: float, window: float) -> "_Expected":
        renewed = Renewed(part, age, np.array(self.times))
        return _Expected(
            renewed, np.ones(len(self.times)), renewed.error(window)
        )

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
        return Renewed(part, age, np.array(self.times)).failed_by(ends)


class Renewed:
    """``part`` put in new at each of ``times`` on its clock, whatever its
    age, and when it fails (run to failure, with no times), from ``age``:
    from new after each of the times, so what it does in the stretches
    between them is independent."""

    def __init__(self, part, age: float, times: np.ndarray):
        cuts = np.unique(times)
        self.part = part
        self.starts = np.concatenate([[0.0], cuts[cuts > 0.0]])
        self.lengths = np.append(np.diff(self.starts), np.inf)
        self.first_age = 0.0 if cuts.size and cuts[0] <= 0.0 else age

    def _summed(self, ends, each) -> np.ndarray:
        """The sum of ``each(ran, age)`` over the stretches up to each of
        ``ends``, what the part ran in each and its age as it started."""
        ends = np.asarray(ends, float)
        out = np.zeros(ends.shape)
        for k, (start, length) in enumerate(zip(self.starts, self.lengths)):
            ran = np.clip(ends - start, 0.0, length)
            if np.any(ran > 0.0):
                found = each(ran, self.first_age if k == 0 else 0.0)
                out += np.asarray(found, float).reshape(ends.shape)
        return out

    def failures(self, ends) -> np.ndarray:
        """The part's expected failures from 0 to each of ``ends``."""
        return self._summed(
            ends,
            lambda ran, age: self.part.failures(
                ran, age=age
            ).expected_failures,
        )

    def failed_by(self, ends) -> np.ndarray:
        """The chance it fails at least once by each of ``ends``."""

        def none(ran, age) -> np.ndarray:
            with np.errstate(divide="ignore"):  # (sure to fail)
                return np.log1p(-self.part.failures(ran, age=age).probability)

        return -np.expm1(self._summed(ends, none))

    def error(self, window: float) -> float:
        """How far ``failures`` can be out anywhere in ``[0, window]``:
        each stretch by no more than its own count's grid."""
        starts = self.starts[self.starts < window]
        lengths = np.diff(np.append(starts, window))
        if not lengths.size:
            return 0.0
        out = self.part._failures_error(float(lengths[0]), self.first_age)
        later = lengths[1:]
        if later.size:
            out += later.size * self.part._failures_error(float(later.max()))
        return out


class _Expected(NamedTuple):
    """What is expected of a part replaced at given times (as
    ``_inspection_window._Solved`` says it of an inspected one): its
    failures, a replacement at each time, and how far the failures can be
    out anywhere."""

    renewed: Renewed
    found: np.ndarray
    error: float

    def failures(self, ends) -> np.ndarray:
        return self.renewed.failures(ends)

    def cost_errors(self, failed: float, found: float) -> Tuple[float, float]:
        return failed * self.error, failed * self.error


def on_dates(
    does: Union[Inspects, Replaces],
    task,
    usage,
    unit: str,
    ends: np.ndarray,
    seconds: np.ndarray,
    discount: Optional[float],
    notes: List[str],
) -> _Dated:
    """What ``task`` does to the part of ``does`` in the periods that end at
    ``ends`` on the part's clock (in ``unit``), ``seconds`` from the
    forecast's start."""
    _, _, done_s = done_instants(task, usage, notes)
    periods = np.searchsorted(seconds, done_s, side="right")
    periods = np.minimum(periods, ends.size - 1)
    # Within its period on the clock too, to the last bit.
    starts = np.concatenate([[0.0], ends[:-1]])
    times = on_the_clock(usage, unit, done_s)
    times = np.clip(times, starts[periods], ends[periods])
    years = done_s / 3600.0 / _discount.HOURS_A_YEAR
    worth = _discount.factor(discount or 0.0, years)
    if isinstance(does, Replaces):
        price = one_price(task, does.part, notes)
        notes.append(REPLACED)
        notes.append(
            f"Each time the task is done takes a new part, at {price:g}, in "
            "the period it is dated in. That is the task's own cost, which "
            "work_by_period adds up too: count it once."
        )
        return DatedReplacements(
            tuple(times), cost=price, periods=periods, worth=worth
        )
    times, first = once_an_instant(times, float(ends[-1]))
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
        worth=worth[first],
    )
