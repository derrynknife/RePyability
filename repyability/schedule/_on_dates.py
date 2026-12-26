"""What a task does to a part on its dates, for ``failures_by_period``: it
inspects the part for a warning (``DatedRounds``, UC-104), puts a new one
in (``DatedReplacements``, UC-105) or services the unit it is
(``DatedServices``, UC-106). Here is where the task's dates are
on the part's clock, and which period of the forecast each is in.

The part's clock does not say which: a pump that stands on Sundays reads
the same all through the last Sunday of a month as when the next month
starts. What is done is in the period of its date, wherever the clock
stands, and its cost is worth what its date makes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from repyability.maintenance import _dead_on_arrival
from repyability.maintenance._at_times import (
    AtTimes,
    Expected,
    ReplacementsAt,
)
from repyability.maintenance._dead_on_arrival import dead_share
from repyability.maintenance._inspection_counts import InspectionRounds
from repyability.maintenance._inspection_window import _failed_by, _inspected
from repyability.maintenance._serviced_counts import (
    ServicesAt,
    expected_serviced,
    ran_through,
)
from repyability.non_repairable import _failing_chance

from . import _discount
from ._does import (
    INSPECTED,
    REPLACED,
    WHEN_DONE,
    Inspects,
    Replaces,
    done_instants,
    on_the_clock,
    once_an_instant,
    one_price,
)
from ._service import Serviced


@dataclass(frozen=True)
class _Dated(AtTimes):
    """What a task does to a part in a forecast's periods."""

    # The period each time is in, and its discount factor.
    periods: np.ndarray = field(kw_only=True)
    worth: np.ndarray = field(kw_only=True)

    def _before(self, edges: np.ndarray) -> np.ndarray:
        # The windows are the forecast's periods, every one.
        return np.searchsorted(self.periods, np.arange(edges.size))

    def _worth(self) -> np.ndarray:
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

    def dead_at_start(self, part, age: float) -> float:
        """The expected failures of new parts dead on arrival as the
        forecast starts."""
        return 0.0 if age else dead_first(part)

    def _done_by(self, ends: np.ndarray) -> np.ndarray:
        """How many of the times are in the periods up to each that ends at
        one of ``ends``."""
        return self._before(np.r_[0.0, ends])[1:]


@dataclass(frozen=True)
class DatedRounds(_Dated, InspectionRounds):
    """The inspections of a part a task makes in a forecast's periods."""

    def expected(self, part, age: float, window: float):
        return _inspected(*self._model(part, age, window))

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
        model = self._model(part, age, float(ends[-1]))
        return _failed_by(*model, ends, self._done_by(ends))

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

    def expected(self, part, age: float, window: float) -> Expected:
        renewed = Renewed(part, age, np.array(self.times))
        return Expected(
            renewed.failures,
            np.ones(len(self.times)),
            renewed.error(window),
            renewed.in_each,
        )

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
        renewed = Renewed(part, age, np.array(self.times))
        return renewed.failed_by(ends, self._done_by(ends))


@dataclass(frozen=True)
class DatedServices(_Dated, ServicesAt):
    """The services of a unit a task does in a forecast's periods."""

    _ALONE = (
        "The task services the unit, which has no planned replacements: "
        "give no every, resets, since_renewal or calendar with it."
    )

    def expected(self, part, age: float, window: float):
        return expected_serviced(part, age, self, window)

    def failed_by(self, part, age: float, ends: np.ndarray) -> np.ndarray:
        run = np.cumsum(ran_through(part, age, self, ends))
        failed = -np.expm1(-run)
        dead = 0.0 if age else dead_share(part.reliability)
        return dead + (1.0 - dead) * failed

    def dead_at_start(self, part, age: float) -> float:
        if self.in_place and not age:
            # Repaired where it is, it is not dead again.
            return dead_share(part.reliability)
        return super().dead_at_start(part, age)


def dead_first(part) -> float:
    """How many new parts dead on arrival come, on average, before one that
    works."""
    return _dead_on_arrival.dead_first(part.reliability)


class Renewed:
    """``part`` put in new at each of ``times`` on its clock, whatever its
    age, and when it fails (run to failure, with no times), from ``age``:
    from new after each of the times, so what it does in the stretches
    between them is independent.

    What fails as it runs: a part put in at one of the times, or new at 0,
    fails there and then if it is dead on arrival, whether or not the clock
    moves, and those are counted apart (``dead`` for each put in)."""

    def __init__(self, part, age: float, times: np.ndarray):
        cuts = np.unique(times)
        self.part, self.age = part, age
        self.starts = np.concatenate([[0.0], cuts[cuts > 0.0]])
        self.lengths = np.append(np.diff(self.starts), np.inf)
        self.first_age = 0.0 if cuts.size and cuts[0] <= 0.0 else age
        self.dead = dead_first(part)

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

    def _failed(self, ran, age: float) -> np.ndarray:
        """The expected failures as a part put in at ``age`` has ``ran``."""
        if self.dead and age == 0.0:
            age = np.nextafter(0.0, 1.0)  # one known to work
        found = self.part.failures(ran, age=age).expected_failures
        return np.asarray(found, float).reshape(np.shape(ran))

    def failures(self, ends) -> np.ndarray:
        """The part's expected failures as it runs from 0 to each of
        ``ends``."""
        return self._summed(ends, self._failed)

    def in_each(self, ends) -> np.ndarray:
        """Those in each stretch, from 0, that ends at one of ``ends``, in
        order: the few of a new part are not what is left of all those
        before it."""

        def failed(ran, age) -> np.ndarray:
            return np.diff(self._failed(ran, age), prepend=0.0)

        return self._summed(ends, failed)

    def _none(self, ran, age: float) -> np.ndarray:
        """The logarithm of the chance that a part put in at ``age`` that
        worked has not failed as it has ``ran``."""
        if self.dead and age == 0.0:
            age = np.nextafter(0.0, 1.0)  # one known to work
        with np.errstate(divide="ignore"):  # (sure to fail)
            return np.log1p(-_failing_chance(self.part, age, ran))

    def lasted(self, ends) -> np.ndarray:
        """The chance that none that worked has failed by each of
        ``ends``."""
        return np.exp(self._summed(ends, self._none))

    def failed_by(self, ends, done_by) -> np.ndarray:
        """The chance it fails at least once by each of ``ends``, by which so
        many of the times are ``done_by``."""
        put_in = np.asarray(done_by) + (self.age == 0.0)
        works = put_in * -np.log1p(self.dead)
        return -np.expm1(self._summed(ends, self._none) + works)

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


def on_dates(
    does: Union[Inspects, Replaces, Serviced],
    task,
    usage,
    unit: str,
    age: float,
    ends: np.ndarray,
    seconds: np.ndarray,
    discount: Optional[float],
    notes: List[str],
) -> _Dated:
    """What ``task`` does to the part of ``does``, ``age`` old at the
    forecast's start, in the periods that end at ``ends`` on the part's
    clock (in ``unit``), ``seconds`` from the start."""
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
    if isinstance(does, Serviced):
        notes.append(f"{WHEN_DONE}; a service takes no time.")
        notes.append(does.put_right)
        notes.append(
            "The services' own cost is the task's, not the unit's, and is in "
            "none of these costs (work_by_period adds it up)."
        )
        return DatedServices(
            tuple(times),
            **does.does(task, usage, unit, age, notes),
            periods=periods,
            worth=worth,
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
