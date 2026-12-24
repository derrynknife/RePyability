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
step to the last bits. Only the simulations take such a block (its life
depends on when it starts, so it is no renewal process); the exact and
numerical methods refuse it, saying so.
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


def on_clock(rbd) -> bool:
    """Whether a component of ``rbd`` has a life on the diagram's clock
    (a ``ClockLife``) that only the simulations take: all but a duty
    plan's that only time-changes its unit (``_duty.time_change_blocker``),
    whose values over time are its operating time's."""
    from ._duty import time_change_blocker

    return any(
        scheduled(component) is not None
        and time_change_blocker(rbd, node) is not None
        for node, component in rbd.components.items()
    )


class ClockLife:
    """A unit's life on the diagram's clock: what is left of it depends
    on when the unit is put into service (``life_left``), so it is no
    renewal process, and only the simulations (the Python engine) take
    it. A covariate schedule's (``ScheduledLife``) and a duty plan's that
    changes over time (``_duty.PlannedLife``) are such lives."""

    #: Only simulations take it (as a simulated ``StandbyModel``).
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

    def _no_reliability(self, what: str = "reliability") -> Exception:
        """The refusal of the exact and numerical methods (see
        ``is_simulated``), one message whatever ``what`` they need."""
        return NotImplementedError(
            f"Component {self.node!r} {self.lead} on the diagram's clock, "
            "so it has no reliability or mean life of its own: each "
            "unit's life depends on when it is put into service. Only the "
            "simulations take it: availability, cost and "
            "simulate_timelines (the Python engine)."
        )


class ScheduledLife(ClockLife):
    """A unit's life under a covariate schedule on the diagram's clock
    (see the module's notes). It is a life only simulations take: its
    ``sf``, ``ff``, ``mean`` and ``random`` refuse (a unit's life depends
    on when it is put into service), and ``life_left`` draws one.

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
    ``-log(1 - u)``. As a ``ScheduledLife``, only the simulations take
    it."""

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
