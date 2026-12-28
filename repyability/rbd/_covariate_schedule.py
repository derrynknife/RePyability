"""Covariate schedules on a ``RepairableRBD``'s blocks: a block whose life
is a surpyval regression model, run under covariates that change over the
diagram's time (a load stepping between levels).

In plain words: the schedule is on the system's clock, not the unit's. A
pump run at 60% load for the first 2,000 hours and at 85% after that is at
85% from hour 2,000 whatever unit is fitted then. A unit put in at hour
2,500 is new, but runs at 85% from the start; a repair or replacement
resets its age as its repair says (a replacement makes it new, imperfect
repair leaves it a virtual age), while the schedule keeps running.

How a unit's life is drawn depends on the kind of regression:

- **Proportional and additive hazards** (``HAZARD_BASED``): the hazard at
  any moment is the model's hazard at the unit's age and the covariates in
  force then, ``h(a, Z(t))`` (``h0(a) exp(beta Z(t))`` for proportional
  hazards). Over a step of the schedule, where ``Z`` is constant, the
  cumulative hazard a unit takes on from age ``a`` to ``b`` is
  ``Hf(b, Z) - Hf(a, Z)``, exactly.
- **Accelerated failure time and accelerated life** (``TIME_SCALING``): the
  covariates speed the unit's clock up or slow it down (the cumulative
  exposure model). A unit carries its cumulative hazard into each step, at
  the age that has that cumulative hazard at the step's covariates, and
  ages on from there. Imperfect repair, partial restoration and a start
  at a given age, which would need a virtual age on a clock that changes
  speed, are refused.
- **Other kinds** (proportional odds, distributional) have no hazard that
  follows the covariates in force alone, so they are refused.

A unit's life is drawn by inverting its cumulative hazard along the steps
from the time it is put into service: from one uniform ``u``, the time at
which the cumulative hazard reaches ``-log(1 - u)``, found within its
step to the last bits. Such a block is no renewal process, as its life
depends on when it starts: its values over time are worked out by
``_clock_renewal``, on ``ClockLife``'s methods, and what it leaves the exact
and numerical methods refuse, naming the simulation.
"""

import math
from typing import Any, Optional

import numpy as np

#: The most steps ``_solve`` takes (it ends long before, in practice in
#: two or three).
_MAX_STEPS = 2000
#: The relative accuracy surpyval's quadrature works a cumulative hazard
#: along a ``CovariatePath`` out to (its documented 1e-10), to which a
#: life along one is found (``PathLife.lives_left``).
PATH_RTOL = 1e-10
#: The ages a search for lives along a path first asks for, and how far past
#: a typical life it looks before a unit is one that never fails.
_AGES, _NEVER = 1024, 2.0**200
#: A path is followed in stretches (``PathLife._stretches``) of at most this
#: share of the time asked for, and at most so many of them, over each of
#: which its pace is a quartic to this relative accuracy.
_PARTS, _MOST_PARTS, _SMOOTH = 64, 6000, 1e-5
#: Where in a stretch that is looked at (Chebyshev's points, so not at its
#: ends, where the path may jump), and what the quartic through every other
#: one of them is at those between.
_INSIDE = 0.5 - 0.5 * np.cos(np.pi * (np.arange(9) + 0.5) / 9)
_QUARTIC = np.vander(_INSIDE[1::2], 5) @ np.linalg.inv(
    np.vander(_INSIDE[::2], 5)
)

#: The components' spec keys a covariate schedule cannot go with, and why.
_REFUSED_KEYS = {
    "standby": (
        "a standby group, whose spares age at their dormant rate on a "
        "clock of their own"
    ),
    "duty": (
        "operated part of the time (a duty), which rescales a "
        "distribution's time: give the covariates the block runs at on "
        "the calendar instead (a step at no load while it stands)"
    ),
}


def is_scheduled(model) -> bool:
    """Whether ``model`` is a life on the diagram's clock (a
    ``ClockLife``: under a covariate schedule, or on a duty plan that
    changes over time)."""
    return isinstance(model, ClockLife)


def scheduled(component) -> Optional["ClockLife"]:
    """The ``ClockLife`` of a ``RepairableRBD`` component (a
    ``NonRepairable``), or None for one whose life does not depend on
    when it is put into service."""
    life = getattr(component, "reliability", None)
    return life if isinstance(life, ClockLife) else None


class ClockLife:
    """A unit's life on the diagram's clock: what is left of it depends
    on when the unit is put into service (``life_left``), so it is no
    renewal process, and has no reliability of its own. A covariate
    schedule's (``ScheduledLife``) or path's (``PathLife``) and a duty
    plan's that changes over time (``_duty.PlannedLife``) are such lives.
    The simulations draw them, and ``_clock_renewal`` works out their
    values over time."""

    #: What takes a life by its reliability refuses it, as it refuses one
    #: that only simulations take (a simulated ``StandbyModel``).
    is_simulated = True
    #: Whether an age has no one meaning on it (the unit's clock changes
    #: speed), so that a virtual age and a start at an age are refused.
    clock = False
    node: Any = None
    #: How a message names what the block runs on.
    lead = "runs on a covariate schedule"
    #: Why an age has no one meaning on it (with ``clock``).
    aged = (
        "with an accelerated failure time (or life) model, whose clock "
        "changes speed with the covariates"
    )

    def life_left(self, t0: float, age: float, u: float) -> float:
        raise NotImplementedError  # pragma: no cover - each has its own

    def operated_between(self, t0: float, t1: float) -> float:
        """The unit's operating time from ``t0`` to ``t1`` of the
        diagram's clock, which a virtual age counts: the time itself, but
        on a duty plan that changes (``_duty.PlannedLife``)."""
        return t1 - t0

    def operated_for(self, t0: float, x: float) -> float:
        """The unit's operating time over the ``x`` of the diagram's clock
        from ``t0``: ``x`` itself (but on a duty plan that changes)."""
        return x

    # -- What its values over time are worked out from (_clock_renewal) -----

    @property
    def cycle(self) -> Optional[float]:
        """The period after which what it runs under repeats, if it does."""
        return None

    def failed(self, since: np.ndarray, to: np.ndarray) -> np.ndarray:
        """The chance that a unit new at each time ``since`` (a row each)
        has failed by each time ``to`` (0 for one after it)."""
        raise NotImplementedError  # pragma: no cover - each has its own

    def changes(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which its hazard may jump, in
        order."""
        raise NotImplementedError  # pragma: no cover - each has its own

    def bends(self, stop: float) -> np.ndarray:
        """The times that part ``(0, stop)`` into stretches over which what
        it runs under changes little, if it does between ``changes``."""
        return np.empty(0)

    def laws(self, at: np.ndarray):
        """The lives a new unit would have were it to run all along as it
        does at each time ``at``: the lives (each with its ``qf``), which of
        them is each time's, and the units of its age that pass in one of
        the clock's then."""
        raise NotImplementedError  # pragma: no cover - each has its own

    def unfollowed(self, stop: Optional[float] = None) -> Optional[str]:
        """Why its values up to ``stop`` (a typical life, if not given) are
        not worked out from these, in words; None where they are."""
        return None

    def _no_reliability(self, what: str = "reliability") -> Exception:
        """The refusal of the exact and numerical methods (see
        ``is_simulated``), one message whatever ``what`` they need."""
        return NotImplementedError(
            f"Component {self.node!r} {self.lead} on the diagram's clock, "
            "so it has no reliability or mean life of its own: each "
            "unit's life depends on when it is put into service. Its values "
            "over time are worked out from new, for a unit repaired as new "
            "with no task, test or shutdown (point_availability(), "
            "mission_availability(), expected_events(), expected_cost()); "
            "simulate anything else: availability(), cost() or "
            "simulate_timelines() (the Python engine)."
        )


class ScheduledLife(ClockLife):
    """A unit's life under a covariate schedule on the diagram's clock
    (see the module's notes). Its ``sf``, ``ff``, ``mean`` and ``random``
    refuse, as a unit's life depends on when it is put into service:
    ``life_left`` draws one, and ``failed`` gives the chance that one has
    ended.

    Parameters
    ----------
    model : surpyval regression model
        A fitted parametric regression model of proportional or additive
        hazards, accelerated failure time or accelerated life.
    schedule : surpyval StepSchedule
        The covariates in force over the diagram's time, from 0 (its
        start at or before 0), open-ended or cyclic.
    node : hashable
        The block's name, for the messages.
    """

    def __init__(self, model: Any, schedule: Any, node: Any = None):
        from surpyval.univariate.regression import StepSchedule
        from surpyval.univariate.regression.kinds import (
            HAZARD_BASED,
            TIME_SCALING,
        )

        from .regression_node import _is_semiparametric, covariate_count

        lead = f"Component {node!r}: its covariates"
        if not isinstance(schedule, StepSchedule):
            raise TypeError(
                f"{lead} must be a surpyval StepSchedule (the covariates "
                "in force over the diagram's time, e.g. "
                "StepSchedule.from_changepoints([0, 2000], [[0.6], "
                f"[0.85]])), got {type(schedule).__name__}."
            )
        kind = getattr(model, "kind", None)
        if kind is None or not callable(getattr(model, "Hf", None)):
            raise ValueError(
                f"{lead} need a fitted surpyval regression model as its "
                f"reliability (e.g. surv.WeibullPH.fit(x, Z=...)), got a "
                f"{type(model).__name__}."
            )
        if _is_semiparametric(model):
            raise ValueError(
                f"{lead}: its reliability is a semiparametric model (a "
                "Cox model), whose baseline ends at the data, so lives "
                "past it cannot be drawn. Fit a parametric regression "
                "(e.g. surv.WeibullPH) in surpyval."
            )
        if kind in HAZARD_BASED:
            self.clock = False
        elif kind in TIME_SCALING:
            self.clock = True
        else:
            raise ValueError(
                f"{lead}: its reliability is a {kind} model, whose hazard "
                "at a moment does not follow from the covariates in force "
                "then, so a schedule on the diagram's clock is not "
                "defined for it. Fit a proportional hazards, additive "
                "hazards, accelerated failure time or accelerated life "
                "model in surpyval."
            )
        edges = np.asarray(schedule.edges, dtype=float)
        if not schedule.start <= 0.0:
            raise ValueError(
                f"{lead} start at {schedule.start:g}, and must say the "
                "covariates from 0, the start of the diagram's time."
            )
        if schedule.period is None and np.isfinite(edges[-1]):
            raise ValueError(
                f"{lead} end at {edges[-1]:g}, and must say the "
                "covariates at every time after 0: build the schedule "
                "with StepSchedule.from_changepoints (its last value "
                "held on) or StepSchedule.cyclic."
            )
        fitted = covariate_count(model)
        if fitted is not None and schedule.p != fitted:
            raise ValueError(
                f"{lead} have {schedule.p} column(s), and the model was "
                f"fitted with {fitted}."
            )
        self.model = model
        self.schedule = schedule
        self.node = node
        self._edges = edges
        self._rows = [
            np.asarray(row, dtype=float)[np.newaxis, :]
            for row in np.asarray(schedule.Z, dtype=float)
        ]
        self._period = schedule.period
        # Each step's end, as its start, within one period (or once).
        self._ends = edges[1:].copy()
        if self._period is not None:
            self._ends[-1] = edges[0] + self._period
        # A typical life at each step's covariates: where a search for a
        # life in an open-ended step starts (its result does not depend on
        # it, only how many doublings it takes).
        try:
            self._scales = [
                float(np.ravel(model.qf(np.array([0.5]), row))[0])
                for row in self._rows
            ]
            probe = [
                float(np.ravel(model.Hf(np.array([s]), row))[0])
                for s, row in zip(self._scales, self._rows)
            ]
        except (ArithmeticError, LookupError, TypeError, ValueError) as e:
            raise ValueError(
                f"{lead}: the model cannot be evaluated at them "
                f"({type(e).__name__}: {e})."
            ) from e
        if not all(
            0.0 < s < math.inf and math.isfinite(h)
            for s, h in zip(self._scales, probe)
        ):
            raise ValueError(
                f"{lead}: the model has no proper life at some of them "
                "(its median or cumulative hazard there is not finite)."
            )
        #: Its steps as far as they have been written out (``_steps_to``).
        self._written: Optional[tuple] = None
        #: For ``TIME_SCALING``, how many times as fast as at the first
        #: row's covariates its clock runs at each row's.
        self._speeds = self._scales[0] / np.array(self._scales)

    # -- What it refuses ---------------------------------------------------

    def sf(self, x):
        raise self._no_reliability()

    def ff(self, x):
        raise self._no_reliability()

    def Hf(self, x):
        raise self._no_reliability()

    def mean(self):
        raise self._no_reliability("mean life")

    def random(self, size):
        raise self._no_reliability("draws without a start time")

    # -- Its life from any time (see ``_clock_renewal``) --------------------

    def _steps_to(self, stop: float):
        """When each step in force between 0 and ``stop`` starts (the first
        at 0) and which row of covariates it has."""
        if self._written is None or self._written[0] < stop:
            # (Written out twice as far, so that it is seldom again.)
            far = 2.0 * stop if stop > 0.0 else 1.0
            starts, _, _ = self.schedule.segments(far)
            which = np.arange(starts.size) % len(self._rows)
            last = int(np.searchsorted(starts, 0.0, side="right")) - 1
            starts = np.append(0.0, starts[last + 1 :])
            self._written = far, starts, which[last:]
        _, starts, which = self._written
        some = max(int(np.searchsorted(starts, stop, side="left")), 1)
        return starts[:some], which[:some]

    def changes(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which its covariates change."""
        return self._steps_to(stop)[0][1:]

    def laws(self, at: np.ndarray):
        """The lives it would have at the covariates in force at each time
        ``at`` all along (see ``ClockLife.laws``)."""
        starts, which = self._steps_to(float(np.max(at)) * (1.0 + 1e-9))
        now = which[np.searchsorted(starts, at, side="right") - 1]
        rows, now = np.unique(now, return_inverse=True)
        laws = [_AtRow(self.model, self._rows[k]) for k in rows]
        return laws, now, np.ones(now.size)

    @property
    def cycle(self) -> Optional[float]:
        return self._period

    def unfollowed(self, stop: Optional[float] = None) -> Optional[str]:
        return _not_followed(self, self._rows)

    def failed(self, since: np.ndarray, to: np.ndarray) -> np.ndarray:
        return -np.expm1(-self.taken(since, to))

    def taken(self, since: np.ndarray, to: np.ndarray) -> np.ndarray:
        """The cumulative hazard that a unit new at each time ``since`` (a
        row each) has taken on by each time ``to``, in order (0 for one
        before it)."""
        starts, which = self._steps_to(float(to[-1]))
        # (From the step that the first of them is put in in.)
        met = np.searchsorted(starts, np.min(since), side="right") - 1
        starts, which = starts[met:], which[met:]
        now = np.maximum(np.searchsorted(starts, to, side="right") - 1, 0)
        if self.clock:
            # Its clock runs at each step's own speed.
            speeds = self._speeds[which]
            run = np.append(0.0, np.cumsum(speeds[:-1] * np.diff(starts)))
            by, begun = (
                run[k] + speeds[k] * (t - starts[k])
                for k, t in (
                    (now, to),
                    (np.searchsorted(starts, since, side="right") - 1, since),
                )
            )
            ages = np.maximum(by - begun[:, None], 0.0)
            first = np.zeros(to.size, dtype=int)
            return self._hazard(ages, first) - self._hazard(0.0 * ages, first)
        # Each step's hazard over the ages that it is met at: at its start,
        # at its end and at each time in it.
        n = starts.size
        ages = np.concatenate([starts, starts[1:], to]) - since[:, None]
        ages = np.maximum(ages, 0.0)
        hazard = self._hazard(
            ages, np.concatenate([which, which[:-1], which[now]])
        )
        start, end = hazard[:, :n], hazard[:, n : 2 * n - 1]
        before = np.zeros_like(start)
        np.cumsum(end - start[:, :-1], axis=1, out=before[:, 1:])
        return (before - start)[:, now] + hazard[:, 2 * n - 1 :]

    def _hazard(self, ages: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """The model's cumulative hazard at each of ``ages``, at the row of
        covariates that ``rows`` gives for its column."""
        Z = np.tile(np.concatenate(self._rows)[rows], (ages.shape[0], 1))
        with np.errstate(all="ignore"):
            out = self.model.Hf(ages.ravel(), Z)
        return np.asarray(out, dtype=float).reshape(ages.shape)

    # -- Its draws ---------------------------------------------------------

    def _curves(self, k: int):
        """The model's cumulative hazard and hazard over ages at step
        ``k``'s covariates, and its quantile there (a starting guess)."""
        row = self._rows[k]
        model = self.model

        def H(x: float) -> float:
            return float(np.ravel(model.Hf(np.array([x]), row))[0])

        def h(x: float) -> float:
            return float(np.ravel(model.hf(np.array([x]), row))[0])

        def guess(target: float) -> float:
            p = -math.expm1(-target)
            if not p < 1.0:
                return math.nan
            return float(np.ravel(model.qf(np.array([p]), row))[0])

        return H, h, guess

    def _step_at(self, t: float):
        """The step in force at time ``t`` (at least the schedule's start):
        its index and its period (0 for a schedule that is not cyclic)."""
        edges = self._edges
        last = len(self._rows) - 1
        n = 0
        if self._period is not None:
            n = int(math.floor((t - edges[0]) / self._period))
            t = t - n * self._period
        k = int(np.searchsorted(edges, t, side="right")) - 1
        return min(max(k, 0), last), n

    def _bounds(self, k: int, n: int):
        """When step ``k`` of period ``n`` starts and ends."""
        shift = 0.0 if self._period is None else n * self._period
        return self._edges[k] + shift, self._ends[k] + shift

    def _next(self, k: int, n: int):
        """The step after step ``k`` of period ``n``."""
        if k + 1 < len(self._rows):
            return k + 1, n
        return 0, n + 1

    def life_left(self, t0: float, age: float, u: float) -> float:
        """The operating time to failure of a unit put into (or back in)
        service at time ``t0`` of the diagram at ``age`` (its virtual age;
        0 for a new unit), from the uniform ``u``: the time at which its
        cumulative hazard along the schedule from ``t0`` reaches ``-log(1
        - u)``. ``inf`` if it never does."""
        exposure = -math.log1p(-u) if u < 1.0 else math.inf
        if not exposure > 0.0:
            return 0.0
        if not math.isfinite(exposure):
            return math.inf
        k, n = self._step_at(t0)
        t = t0
        a = age  # the age at t (on this step's clock, for TIME_SCALING)
        taken = 0.0  # the cumulative hazard taken on since t0
        while True:
            _, end = self._bounds(k, n)
            H, h, guess = self._curves(k)
            scale = self._scales[k]
            if self.clock and t > t0:
                # At the age with the cumulative hazard carried in, at
                # this step's covariates.
                a = _solve(H, h, taken, 0.0, math.inf, guess(taken), scale)
            at_a = H(a)
            # What it must reach from a, on this step's curve.
            target = at_a + (exposure - taken)
            length = max(end - t, 0.0)
            if math.isfinite(length):
                at_end = H(a + length)
                if at_end < target:
                    taken = at_end if self.clock else taken + (at_end - at_a)
                    a += length
                    t = max(end, t)
                    k, n = self._next(k, n)
                    continue
                x = _solve(H, h, target, a, a + length, guess(target), scale)
            else:
                x = _solve(H, h, target, a, math.inf, guess(target), scale)
            return (t - t0) + (x - a)

    def __repr__(self) -> str:
        return (
            f"ScheduledLife({type(self.model).__name__}, "
            f"schedule={self.schedule!r})"
        )


class _AtRow:
    """The life of a regression ``model`` at one row of covariates, as its
    quantile function: of the units that work at age 0 (a normal life, say,
    may end before it)."""

    def __init__(self, model, row: np.ndarray):
        self.model = model
        self.row = np.reshape(row, (1, -1))
        self.before = float(np.ravel(model.ff(np.zeros(1), self.row))[0])

    def qf(self, p) -> np.ndarray:
        p = self.before + (1.0 - self.before) * np.ravel(p)
        return np.ravel(self.model.qf(p, self.row))


def _not_followed(life, rows) -> Optional[str]:
    """Why the life of a unit put in at any time is not worked out from its
    regression model's functions at each of ``rows`` of covariates (see
    ``ClockLife.unfollowed``), in words; None where it is."""
    model, p = life.model, np.array([1e-9, 1e-3, 0.1, 0.5, 0.9, 0.999])
    quantiles = np.array([_AtRow(model, row).qf(p) for row in rows])
    if life.clock:
        # Its clock is to run at one speed at each row's covariates.
        shape = quantiles / quantiles[:, 3:4]
        if not np.allclose(shape, shape[0], rtol=1e-9, atol=0.0):
            return (
                "its covariates move its life other than by a scale (they "
                "speed up some ages more than others)"
            )
        return None
    ages = np.append(quantiles.ravel() * 1e-3, quantiles.ravel())
    ages = np.unique(ages[(ages > 0.0) & np.isfinite(ages)])
    for row in rows:
        with np.errstate(all="ignore"):
            hazard = np.ravel(model.hf(ages, np.reshape(row, (1, -1))))
        if not np.all(hazard >= 0.0):  # (or no number)
            return "its hazard falls below 0 at some ages under its covariates"
    return None


class SinceService:
    """A covariate that rises with the time since the last service:
    ``fresh + rate * (t - s)``, ``s`` the last service at or before ``t``
    on the diagram's clock (before the first, the last before 0, ``since``
    before it). A vectorised function of time for surpyval's
    ``CovariatePath.from_callable``, with its jumps at the services; plain
    data, so a diagram given its path pickles and saves.

    Parameters
    ----------
    times : sequence of float
        The services, on the diagram's clock.
    fresh, rate : sequence of float
        The covariates just after a service, and how fast each rises per
        unit of time since it.
    since : float
        The time since the last service before 0, at 0.
    """

    def __init__(self, times, fresh, rate, since: float = 0.0):
        self.times = np.unique(np.asarray(times, dtype=float))
        self.fresh = np.asarray(fresh, dtype=float)
        self.rate = np.asarray(rate, dtype=float)
        self.since = float(since)

    def __call__(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        last = np.full(t.shape, -self.since)
        if self.times.size:
            k = np.searchsorted(self.times, t, side="right") - 1
            last = np.where(k >= 0, self.times[np.maximum(k, 0)], last)
        return self.fresh + self.rate * (t - last)[..., np.newaxis]

    @property
    def p(self) -> int:
        """How many covariates it gives."""
        return int(self.fresh.size)

    def path(self):
        """Its surpyval ``CovariatePath``."""
        from surpyval.univariate.regression import CovariatePath

        return CovariatePath.from_callable(
            self, p=self.fresh.size, breakpoints=self.times
        )

    def to_dict(self) -> dict:
        return {
            "since_service": {
                "times": self.times.tolist(),
                "fresh": self.fresh.tolist(),
                "rate": self.rate.tolist(),
                "since": self.since,
            }
        }


class _Shifted:
    """A covariate function read ``shift`` later: a path on a unit's own
    ages, from the one on the diagram's clock (picklable)."""

    def __init__(self, func, shift: float):
        self.func = func
        self.shift = float(shift)

    def __call__(self, t) -> np.ndarray:
        return np.asarray(self.func(np.asarray(t, dtype=float) + self.shift))


class PathLife(ClockLife):
    """A unit's life along a covariate path that changes continuously on
    the diagram's clock (a surpyval ``CovariatePath``, or the time since
    the last service, ``SinceService``, which gives one): its hazard at
    age ``a`` at time ``t`` is the model's at ``Z(t)``. A unit put into
    service at ``t0`` at age ``a0`` sees the path on its own ages,
    ``Z(a - a0 + t0)``, along which surpyval works out its cumulative hazard
    (``Hf_tvc``, by its own quadrature, or the cumulative exposure for
    accelerated failure time or life), its panels ending where the path
    jumps or kinks (``on_ages``); its life is where that reaches
    ``-log(1 - u)``. As a ``ScheduledLife``, it has no reliability of its
    own."""

    lead = "runs on a covariate path"

    def __init__(self, model: Any, path: Any, node: Any = None):
        from surpyval.univariate.regression.kinds import (
            HAZARD_BASED,
            TIME_SCALING,
        )

        from .regression_node import _is_semiparametric, covariate_count

        lead = f"Component {node!r}: its covariate path"
        if isinstance(path, SinceService):
            path = path.path()
        kind = getattr(model, "kind", None)
        if kind is None or not callable(getattr(model, "Hf_tvc", None)):
            raise ValueError(
                f"{lead} needs a fitted surpyval regression model as its "
                "reliability (e.g. surv.WeibullPH.fit(x, Z=...)), got a "
                f"{type(model).__name__}."
            )
        if _is_semiparametric(model):
            raise ValueError(
                f"{lead}: its reliability is a semiparametric model (a "
                "Cox model), whose baseline ends at the data, so lives "
                "past it cannot be drawn. Fit a parametric regression "
                "(e.g. surv.WeibullPH) in surpyval."
            )
        if kind in HAZARD_BASED:
            self.clock = False
        elif kind in TIME_SCALING:
            self.clock = True
        else:
            raise ValueError(
                f"{lead}: its reliability is a {kind} model, whose hazard "
                "at a moment does not follow from the covariates then. Fit "
                "a proportional hazards, additive hazards, accelerated "
                "failure time or accelerated life model in surpyval."
            )
        if not path.start <= 0.0:
            raise ValueError(
                f"{lead} starts at {path.start:g}, and must say the "
                "covariates from 0, the start of the diagram's time."
            )
        fitted = covariate_count(model)
        if fitted is not None and path.p != fitted:
            raise ValueError(
                f"{lead} has {path.p} column(s), and the model was fitted "
                f"with {fitted}."
            )
        self.model = model
        self.schedule = path
        self.node = node
        # The path's points, and its values there and just after each (one
        # through points alone starts at a time: surpyval's ``start``).
        self._points: Optional[tuple] = None
        if path.period is None and math.isfinite(path.start):
            at = np.append(path.start, path.breakpoints(math.inf))
            at = np.unique(at)
            sides = [path(at), path(np.nextafter(at, math.inf))]
            self._points = at, np.stack(sides, axis=1).reshape(-1, path.p)
        #: Its median life at the covariates at 0 (see ``_pace``), and its
        #: stretches as far as they have been worked out (``_stretches``).
        self._median = float(_AtRow(model, self._rows([0.0])).qf(0.5)[0])
        self._parted: Optional[np.ndarray] = None

    def sf(self, x):
        raise self._no_reliability()

    def ff(self, x):
        raise self._no_reliability()

    def Hf(self, x):
        raise self._no_reliability()

    def mean(self):
        raise self._no_reliability("mean life")

    def random(self, size):
        raise self._no_reliability("draws without a start time")

    def _rows(self, t) -> np.ndarray:
        """The covariates at the times ``t`` of the diagram's clock, a
        row each."""
        return np.asarray(self.schedule(t), dtype=float)

    # -- Its life from any time (see ``_clock_renewal``) --------------------

    def changes(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which it says its path jumps or
        kinks."""
        path, period = self.schedule, self.schedule.period
        if period is None:
            found = np.asarray(path.breakpoints(math.inf), dtype=float)
        else:
            each = np.append(0.0, path.breakpoints(period))
            each = np.unique(np.mod(each, period))
            shifts = np.arange(math.ceil(stop / period)) * period
            found = (shifts[:, None] + each).ravel()
        found = np.unique(found)
        return found[(found > 0.0) & (found < stop)]

    def _pace(self, t: np.ndarray) -> np.ndarray:
        """What its covariates at each time ``t`` make of its life: how fast
        its clock runs (as many times as at 0), or its hazard at one age."""
        t = np.ravel(t)
        rows = self._rows(t)
        if self.clock:
            half = np.full(t.size, 0.5)
            return self._median / np.ravel(self.model.qf(half, rows))
        ages = np.full(t.size, self._median)
        return np.ravel(self.model.hf(ages, rows))

    def bends(self, stop: float) -> np.ndarray:
        """The ends of the stretches (``_stretches``) up to ``stop``."""
        ends = self._stretches(stop)
        return ends[(ends > 0.0) & (ends < stop)]

    def _stretches(self, stop: float) -> np.ndarray:
        """Times from 0 to ``stop`` or past it, such that between each and
        the next its pace is a quartic to ``_SMOOTH``: its ``changes``, and
        what is between them halved until it is."""
        if self._parted is not None and self._parted[-1] >= stop:
            return self._parted
        cuts = np.concatenate([[0.0], self.changes(stop), [stop]])
        many = np.ceil(np.diff(cuts) / (stop / _PARTS)).astype(int)
        at = np.repeat(cuts[:-1], many)
        nth = np.arange(at.size) - np.repeat(np.cumsum(many) - many, many)
        width = np.repeat(np.diff(cuts) / many, many)
        at = at + nth * width
        kept = [cuts]
        while at.size:
            kept.append(at)
            if sum(each.size for each in kept) > _MOST_PARTS:
                break  # (``unfollowed`` says so)
            points = at[:, None] + width[:, None] * _INSIDE
            pace = self._pace(points).reshape(points.shape)
            off = np.abs(pace[:, 1::2] - pace[:, ::2] @ _QUARTIC.T)
            rough = np.max(off, axis=1) > _SMOOTH * np.max(pace, axis=1)
            rough &= width > 1e-9 * stop
            width = np.repeat(width[rough] / 2, 2)
            at = np.repeat(at[rough], 2) + width * np.tile([0, 1], rough.sum())
        self._parted = np.unique(np.concatenate(kept))
        return self._parted

    def laws(self, at: np.ndarray):
        """See ``ClockLife.laws``."""
        rows, now = np.unique(self._rows(at), axis=0, return_inverse=True)
        laws = [_AtRow(self.model, row) for row in rows]
        return laws, np.ravel(now), np.ones(at.size)

    @property
    def cycle(self) -> Optional[float]:
        return self.schedule.period

    def unfollowed(self, stop: Optional[float] = None) -> Optional[str]:
        ends = self._stretches(self._median if stop is None else stop)
        if ends.size > _MOST_PARTS:
            return "its covariates change too often to be followed"
        some = np.linspace(0, ends.size - 2, min(ends.size - 1, 16))
        return _not_followed(self, self._rows(ends[some.astype(int)] + 0.0))

    def failed(self, since: np.ndarray, to: np.ndarray) -> np.ndarray:
        """See ``ClockLife.failed``: its hazard summed over each of its
        stretches and between the times ``to``, or its clock's pace."""
        ends = self._stretches(float(np.max(to)))
        if self.clock:
            # Its age, at the pace of its clock at 0.
            each = _gauss_over(self._pace, ends[:-1], ends[1:])
            run = np.append(0.0, np.cumsum(each))
            by, begun = (
                run[k] + _gauss_over(self._pace, ends[k], t)
                for k, t in (
                    (np.searchsorted(ends, t, side="right") - 1, t)
                    for t in (to, since)
                )
            )
            ages = np.append(0.0, np.maximum(by - begun[:, None], 0.0))
            with np.errstate(all="ignore"):
                hazard = self.model.Hf(ages, self._rows(np.zeros(1)))
            taken = np.reshape(hazard[1:] - hazard[0], (since.size, -1))
            return -np.expm1(-taken)
        inside = ends[(ends > np.min(since)) & (ends < np.max(to))]
        at = np.unique(np.concatenate([inside, to]))
        # What is taken on between each of these and the one before it. The
        # hazard of a young unit may go as any power of its age, so what is
        # summed is by the fifth root of its age.
        low = np.append(np.min(since), at[:-1]) - since[:, None]
        high = np.maximum(at - since[:, None], 0.0)
        low = np.minimum(np.maximum(low, 0.0), high)
        taken = np.zeros(low.shape)
        young = low < 2.0 * (high - low)
        for some, points in ((young, 16), (~young & (high > low), 5)):
            row, col = np.nonzero(some)
            start, end = since[row, None], at[col, None]

            def hazard(z: np.ndarray, start=start, end=end) -> np.ndarray:
                ages = z**5
                rows = self._rows(np.minimum(start + ages, end).ravel())
                found = np.ravel(self.model.hf(ages.ravel(), rows))
                return found.reshape(z.shape) * 5.0 * z**4

            if row.size:
                a, b = low[row, col] ** 0.2, high[row, col] ** 0.2
                taken[row, col] = _gauss_over(hazard, a, b, points)
        total = np.cumsum(taken, axis=1)
        return -np.expm1(-total[:, np.searchsorted(at, to)])

    def on_ages(self, t0: float, age: float):
        """The path a unit put into service at ``t0`` at ``age`` sees on
        its own ages: ``Z(a - age + t0)``, with its points, or the times it
        says that it jumps or kinks at, moved with it."""
        from surpyval.univariate.regression import CovariatePath

        path, shift = self.schedule, t0 - age
        if self._points is not None:
            at, values = self._points
            ages = np.repeat(at - shift, 2)
            if ages[0] > 0.0:
                # A unit in service from before the path starts: only what
                # it gathers from its age now on is asked for.
                ages = np.append(0.0, ages)
                values = np.append(values[:1], values, axis=0)
            return CovariatePath.from_points(ages, values)
        period = path.period
        breaks = path.breakpoints(math.inf if period is None else period)
        if period is not None:
            breaks = np.append(0.0, breaks)
        breaks = breaks - shift
        return CovariatePath.from_callable(
            _Shifted(path, shift),
            p=path.p,
            breakpoints=(
                None
                if not breaks.size
                else breaks if period is None else np.mod(breaks, period)
            ),
            period=period,
        )

    def life_left(self, t0: float, age: float, u: float) -> float:
        """The operating time to failure of a unit put into (or back in)
        service at ``t0`` at virtual ``age`` (0 for a new unit), from the
        uniform ``u``: where its cumulative hazard along the path from
        ``t0`` reaches ``-log(1 - u)`` (``inf`` if it never does). See
        ``lives_left``."""
        return float(self.lives_left(t0, age, np.array([u]))[0])

    def lives_left(self, t0: float, age: float, u) -> np.ndarray:
        """``life_left`` for each of the uniforms ``u`` of units put into
        service at ``t0`` at ``age``, which see one path. The cumulative
        hazard from ``age`` (surpyval's ``Hf_tvc``) is worked out at many
        ages in one call, about and below where the lives would be were the
        covariates to stay as they are at ``t0``, and further out until it
        has passed every target; each life then goes on by Newton's steps
        inside the two of those ages either side of it (``_between``), to
        where ``Hf_tvc`` reaches its target to ``PATH_RTOL``."""
        u = np.asarray(u, dtype=float)
        with np.errstate(divide="ignore"):
            exposure = -np.log1p(-u)
        drawn = (exposure > 0.0) & np.isfinite(exposure)
        out = np.where(exposure > 0.0, math.inf, 0.0)
        if not drawn.any():
            return out
        targets = exposure[drawn]
        model, path, row = self.model, self.on_ages(t0, age), self._rows([t0])

        def H(ages: np.ndarray) -> np.ndarray:
            return np.ravel(model.Hf_tvc(ages, path, start=age))

        def h(ages: np.ndarray, gone: np.ndarray) -> np.ndarray:
            rows = self._rows(t0 + (ages - age))
            if self.clock:
                # The age it would have at these covariates all along.
                ages = np.ravel(model.qf(-np.expm1(-gone), rows))
            return np.ravel(model.hf(ages, rows))

        scale = float(np.ravel(model.qf(np.array([0.5]), row))[0])
        used = np.ravel(model.Hf(np.array([age]), row)) if age > 0.0 else 0.0
        about = np.ravel(model.qf(-np.expm1(-(used + targets)), row)) - age
        about = np.where((about > 0.0) & np.isfinite(about), about, scale)
        ages = np.append(
            age, age + np.geomspace(about.min() / 16, about.max() * 2, _AGES)
        )
        gone = np.append(0.0, H(ages[1:]))
        # (It is nan past where an additive hazard has fallen below 0.)
        while gone[-1] < targets.max() and ages[-1] - age < scale * _NEVER:
            more = age + (ages[-1] - age) * np.geomspace(1, 8, 65)[1:]
            ages, gone = np.append(ages, more), np.append(gone, H(more))
        gone = np.maximum.accumulate(
            np.nan_to_num(gone, nan=-1.0, posinf=np.inf)
        )
        place = np.searchsorted(gone, targets)
        ends = place < gone.size
        lives = np.full(targets.shape, math.inf)
        after = place[ends]
        lives[ends] = _between(
            H,
            h,
            targets[ends],
            *ages[[after - 1, after]],
            *gone[[after - 1, after]],
        )
        out[drawn] = lives - age
        return out

    def __repr__(self) -> str:
        return f"PathLife({type(self.model).__name__}, path={self.schedule!r})"


def _gauss_over(f, a, b, points: int = 5) -> np.ndarray:
    """The integral of ``f`` from each of ``a`` to that of ``b``, by the
    Gauss rule of so many ``points``."""
    y, w = np.polynomial.legendre.leggauss(points)
    x = a[:, None] + (b - a)[:, None] * 0.5 * (y + 1.0)
    return 0.5 * (b - a) * (np.reshape(f(x), x.shape) @ w)


def _between(H, h, targets, lo, hi, at_lo, at_hi) -> np.ndarray:
    """The ages, each between its ``lo`` and ``hi``, at which the rising
    cumulative hazard ``H`` (hazard ``h``, of an age and ``H`` there)
    reaches each of ``targets``, ``H`` being ``at_lo`` below it and
    ``at_hi`` at or past it there: ``_solve`` for many at once, from
    where the cubic with the hazard at both ends puts each (or the line
    between them), to within ``PATH_RTOL`` of the target, the accuracy of an
    ``H`` worked out by quadrature."""
    allowed = np.maximum(4.0 * np.spacing(targets), PATH_RTOL * targets)
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = at_hi - at_lo
        s = (targets - at_lo) / rise
        line = lo + (hi - lo) * s
        out, back = rise / h(lo, at_lo), rise / h(hi, at_hi)
        bend = (1 - s) * (out - (hi - lo)) - s * (back - (hi - lo))
        x = line + s * (1 - s) * bend
    x = np.where((lo < x) & (x < hi), x, line)
    x = np.where(np.isfinite(at_hi), x, 0.5 * (lo + hi))
    left = np.arange(targets.size)
    for _ in range(_MAX_STEPS):
        now, target = x[left], targets[left]
        value = H(now)
        off = value - target
        hi[left] = np.where(off >= 0.0, now, hi[left])
        lo[left] = np.where(off < 0.0, now, lo[left])
        low, high = lo[left], hi[left]
        met = np.abs(off) <= allowed[left]
        shut = ~met & (np.nextafter(low, math.inf) >= high)
        x[left[shut]] = high[shut]
        on = ~(met | shut)
        left = left[on]
        if not left.size:
            break
        now, off, value, low, high = (
            each[on] for each in (now, off, value, low, high)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            step = now - off / h(now, value)
        inside = (low < step) & (step < high)
        x[left] = np.where(inside, step, 0.5 * (low + high))
    return x


def _solve(H, h, target, lo, hi, x, scale) -> float:
    """The age ``x`` in ``[lo, hi]`` at which the rising cumulative hazard
    ``H`` (hazard ``h``) reaches ``target``, ``H(lo) <= target`` and, for
    a finite ``hi``, ``H(hi) >= target``: Newton's steps from the guess
    ``x`` kept inside a bracket that each step narrows, halving it (or,
    with no upper end yet, doubling past ``lo`` by ``scale``) where a
    step would leave it; to where ``H(x)`` is ``target`` to the last bits,
    or the bracket's ends are neighbouring numbers. ``inf`` if ``H`` never
    reaches it."""
    if not lo <= x <= hi:
        x = 0.5 * (lo + hi) if math.isfinite(hi) else lo + scale
    for _ in range(_MAX_STEPS):
        if not math.isfinite(x):
            return math.inf
        value = H(x)
        if value >= target:
            hi = x
        else:
            lo = x
        if abs(value - target) <= 4.0 * np.spacing(target):
            return x
        if math.isfinite(hi) and math.nextafter(lo, math.inf) >= hi:
            return hi
        slope = h(x)
        step = x - (value - target) / slope if slope > 0.0 else math.nan
        if lo < step < hi:
            x = step
        elif math.isfinite(hi):
            x = 0.5 * (lo + hi)
        else:
            x = lo + 2.0 * max(lo - x, 0.0) + max(x, scale)
    return hi


def scheduled_life(model, schedule, node) -> ClockLife:
    """A block's life under ``schedule``: a ``ScheduledLife`` on a
    surpyval ``StepSchedule`` (exact steps), or a ``PathLife`` along a
    ``CovariatePath`` (a covariate that changes continuously)."""
    from surpyval.univariate.regression import CovariatePath

    if isinstance(schedule, (CovariatePath, SinceService)):
        return PathLife(model, schedule, node)
    return ScheduledLife(model, schedule, node)


def on_schedules(components: dict) -> dict:
    """The components, each spec with ``"covariates"`` given its life
    under them (a ``ScheduledLife``) as its ``"reliability"``, and the key
    taken off; refuse a spec whose other keys a schedule cannot go with
    (see ``_REFUSED_KEYS``, and for accelerated failure time or life,
    imperfect repair and partial restoration)."""
    out = {}
    for name, component in components.items():
        if isinstance(component, dict) and "covariates" in component:
            schedule = component["covariates"]
            component = {
                key: value
                for key, value in component.items()
                if key != "covariates"
            }
            if schedule is not None:
                for key, why in _REFUSED_KEYS.items():
                    if component.get(key) is not None:
                        raise ValueError(
                            f"Component {name!r} runs on a covariate "
                            f"schedule, and is {why}: the two together "
                            "are not taken."
                        )
                life = scheduled_life(
                    component.get("reliability"), schedule, name
                )
                repair = component.get("repair")
                if isinstance(repair, dict) and repair.get("model") == (
                    "process"
                ):
                    raise ValueError(
                        f"Component {name!r} runs on a covariate "
                        "schedule, and is repaired by a fitted process's "
                        "own rule: give a Kijima repair (kijima1 or "
                        "kijima2) or none."
                    )
                preventive = component.get("preventive")
                restoring = (
                    isinstance(preventive, dict)
                    and preventive.get("restoration") is not None
                )
                if life.clock and (repair is not None or restoring):
                    raise ValueError(
                        f"Component {name!r} runs on a covariate schedule "
                        "with an accelerated failure time (or life) "
                        "model, whose clock changes speed with the "
                        "covariates, so a virtual age (imperfect repair, "
                        "or partial restoration) has no one meaning on "
                        "it: give a proportional or additive hazards "
                        "model, or repairs and tasks that renew."
                    )
                if (
                    isinstance(preventive, dict)
                    and preventive.get("policy") == "condition"
                ):
                    raise ValueError(
                        f"Component {name!r} runs on a covariate "
                        "schedule, and is replaced on condition, whose "
                        "threshold judges the chance of failing before "
                        "the next inspection at the unit's age alone: "
                        "give it age or block replacement, or tests."
                    )
                component = {**component, "reliability": life}
        out[name] = component
    return out


def check(rbd) -> None:
    """Refuse what a diagram ties a block on a covariate schedule into
    that the simulation does not take: a common-cause group, whose
    members fail at their constant rates."""
    for group in rbd.ccf_groups:
        for member in group.members:
            life = scheduled(rbd.components.get(member))
            if life is not None:
                raise ValueError(
                    f"Component {member!r} {life.lead}, and is in a "
                    "common-cause group, whose members fail at constant "
                    "rates: leave it out of the group."
                )


def check_state(rbd, node, state, inspected: bool) -> None:
    """Refuse a start from ``state`` the simulation cannot take for block
    ``node`` on a covariate schedule: one in its long-run state (it has
    none), with a life of its own, at an age on a clock that changes
    speed (accelerated failure time or life), or at an age since a test
    (its life would start before 0); and one that cannot be up at its
    age at the covariates in force at 0 (on a duty plan that changes, at
    its age in operating time)."""
    life = scheduled(rbd.components[node])
    assert life is not None
    lead = f"Component {node!r} {life.lead}"
    if state.stationary:
        raise NotImplementedError(
            f"{lead}, so it has no long-run state: give its state now, or "
            "leave it out (new)."
        )
    if state.own_life:
        raise NotImplementedError(
            f"{lead}: starting it with a life of its own (a measured "
            "level, or its own model) is not taken. Give its age alone, "
            "or leave it out (new)."
        )
    if not state.alive:
        return
    age = (state.age or 0.0) + (state.virtual_age or 0.0)
    if not age:
        return
    if life.clock:
        raise NotImplementedError(
            f"{lead} {life.aged}, so an age has no one meaning on it: "
            "leave it out (new)."
        )
    if inspected:
        raise NotImplementedError(
            f"{lead} and its failures are hidden: its life would be "
            "drawn from its last test, before the diagram's time starts. "
            "Leave it out (new)."
        )
    if getattr(life, "model", None) is None:
        return  # demands at set times: it does not age
    if not isinstance(life, (ScheduledLife, PathLife)):
        # A duty plan's: the age is in operating time.
        model: Any = getattr(life, "model")
        if not float(np.ravel(model.sf(np.array([age])))[0]) > 0.0:
            raise ValueError(
                f"Component {node!r} cannot be up at age {age:g} (in "
                "operating time): its reliability there is 0."
            )
        return
    if isinstance(life, PathLife):
        row = life._rows([0.0])
        if not float(np.ravel(life.model.sf(np.array([age]), row))[0]) > 0:
            raise ValueError(
                f"Component {node!r} cannot be up at age {age:g}: its "
                "reliability there, at the covariates at 0, is 0."
            )
        return
    k, _ = life._step_at(0.0)
    if not life._curves(k)[0](age) < math.inf:
        raise ValueError(
            f"Component {node!r} cannot be up at age {age:g}: its "
            "reliability there, at the covariates in force at 0, is 0."
        )


def schedule_to_dict(schedule) -> dict:
    """A covariate schedule in a JSON-friendly form: its steps' edges (an
    open end as ``None``), its rows of covariates and its period (None
    for one that is not cyclic); a path of the time since a service
    (``SinceService``) as its services and rates. Another
    ``CovariatePath`` (a function of time) has no plain form."""
    from surpyval.univariate.regression import CovariatePath

    if isinstance(schedule, SinceService):
        return schedule.to_dict()
    if isinstance(schedule, CovariatePath):
        raise NotImplementedError(
            "A covariate path given as a function of time has no plain "
            "form to save: keep the diagram in Python (pickle), or give "
            "the covariates as a StepSchedule."
        )
    return {
        "edges": [
            float(e) if math.isfinite(e) else None for e in schedule.edges
        ],
        "values": np.asarray(schedule.Z, dtype=float).tolist(),
        "period": None if schedule.period is None else float(schedule.period),
    }


def schedule_from_dict(d: dict):
    """The covariate schedule ``schedule_to_dict`` wrote."""
    from surpyval.univariate.regression import StepSchedule

    if "since_service" in d:
        ramp = d["since_service"]
        return SinceService(
            ramp["times"], ramp["fresh"], ramp["rate"], ramp["since"]
        )

    edges = list(d["edges"])
    if edges[0] is None:
        edges[0] = -math.inf
    if edges[-1] is None:
        edges[-1] = math.inf
    return StepSchedule(edges, d["values"], period=d.get("period"))
