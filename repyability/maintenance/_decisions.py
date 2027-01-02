"""The numbers behind each maintenance decision for a failure mode: run to
failure, scheduled replacement, failure finding (testing a hidden
failure) and on-condition maintenance.

Each is a small calculator in model time, in the life's time unit, from
the part's life and the prices of what is done: it gives the numbers that
compare the decisions (a cost rate, the failures per unit time, the
chance of a failure first) and, where there is one, the best interval.
Records, workflow and dates are the caller's.

**Run to failure.** The part is replaced when it fails: a failure every
``MTTF`` plus the replacement time, at the unplanned cost.

**Scheduled replacement** at age ``T`` (age replacement): one cycle is the
part's life cut off at ``T``, of mean ``M(T) = integral of R`` to ``T``,
so the failures per unit time are ``(1 - R(T)) / M(T)``, the planned
replacements ``R(T) / M(T)``, and the cost rate ``(planned R(T) +
unplanned (1 - R(T))) / M(T)``.

**Failure finding.** A protective device fails without notice and the
failure is found only at a test, every ``tau``, when it is repaired as
new; a device that has not failed carries its age through the test. A
cycle from new ends at the test that finds the failure, the first or a
later one, and goes on past the ``j``-th with probability ``R(j tau)``, so
the mean cycle is ``tau S(tau)``, ``S(tau) = 1 + sum_{j>=1} R(j tau)``,
and the mean unavailability (the average chance the device is failed when
a demand comes) is::

    U = 1 - MTTF / (tau S(tau)),

which for an exponential life is ``1 - (1 - exp(-lambda tau)) / (lambda
tau)``, close to ``lambda tau / 2``. A device dead on arrival is found by
the next test, as in a ``RepairableRBD``. Demands come at a rate ``r``, so
the multiple failures (a demand met by a failed device) come at ``r U``.

A test that takes a time ``d`` takes the device off line. By the
convention of a tested component of a ``RepairableRBD``, a test starts at
every multiple of ``tau``, the device does not age while it is tested, and
one found failed is back, as new, when the test is over. It is then in
service ``s = tau - d`` between tests, and with ``U_0`` the unavailability
above::

    U = 1 - MTTF / (tau S(s)) = d / tau + (s / tau) U_0(s).

A device every test leaves as new, whatever it finds (overhauled, or
swapped for an overhauled one), starts a cycle at each, so its failures
are found at ``F(s) / tau`` and::

    U = (d + integral_0^s F) / tau.

An exponential life does not age, so the two are the same for it.

A test may see only a share of the failures, and a demand that meets the
device failed may show the failure, which is then repaired: the long run of
that is ``_finding_cycle``'s, for a device that keeps its age. The device
works a mean life and is then hidden failed for ``w`` on average, by the
clock it is in service by, so ``U_0 = w / (MTTF + w)``.

**On condition.** A failure is preceded by a detectable warning (a
potential failure) a time ``X`` before it (the P-F interval). Inspections
every ``tau`` find the warning with probability ``p`` each time. With a
random phase an interval ``x`` holds ``floor(x / tau)`` inspections, and
one more with the chance of its fractional part, so a warning of length
``x`` is missed with probability ``q^floor(x/tau) (1 - p frac(x/tau))``,
``q = 1 - p``; the chance it is found is one less its mean over ``X``.
"""

import math
import warnings
from dataclasses import dataclass, field
from typing import Mapping, NamedTuple, Optional

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import minimize_scalar

from repyability.maintenance._options import check_part, require_life
from repyability.rbd.results import UncertaintyResult, _ResultMapping
from repyability.utils import checks
from repyability.utils.deprecation import refuses_removed_names
from repyability.utils.own_models import owns_models
from repyability.utils.roots import last_within

#: Terms of a failure-finding sum, and the share of the unavailability
#: by which what is left of the sum may be off when it ends.
_MAX_TESTS = 20_000_000
_TAIL = 1e-10
#: The least step down, as a share of the interval, of the search for the
#: longest test interval that meets a target.
_STEP = 0.01
#: The shares of lives between whose ages a life's density is taken, for
#: how far it rises (``_waits_longer``).
_SHARES = np.concatenate(
    (
        np.geomspace(1e-6, 0.01, 16, endpoint=False),
        np.linspace(0.01, 0.99, 197),
        1.0 - np.geomspace(0.01, 1e-6, 17)[1:],
    )
)


def _survival_at(model, times) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    return np.asarray(model.sf(times), dtype=float).reshape(times.shape)


def _failed_at(model, times) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    return np.asarray(model.ff(times), dtype=float).reshape(times.shape)


def _mean_life(model) -> float:
    from repyability.rbd._model_utils import model_mean

    return model_mean(model)


def _finite_mean(model) -> float:
    """The mean life, of a device that keeps its age through its tests: its
    long run is by the renewals' cycles, which need one."""
    mean = _mean_life(model)
    if math.isinf(mean):
        raise NotImplementedError(
            "The device's mean life is infinite (some never fail, or the "
            "life has too heavy a tail), so in the long run it is failed "
            "none of the time, however rarely it is tested: value its tests "
            "over the time you have in mind, with failure_finding_window."
        )
    return mean


def _replacement_time(part) -> float:
    ttr = getattr(part, "time_to_replace", None)
    if ttr is None or isinstance(ttr, str):
        return 0.0
    from repyability.rbd._model_utils import model_mean

    return model_mean(ttr)


def _integral(model, of, until: float) -> float:
    """The integral of ``of(model, times)`` from 0 to ``until``, in pieces
    between the life's knots."""
    from repyability.rbd._mean_lifetime import _integrate, model_knots

    knots = model_knots(model)
    inside = knots[(knots > 0.0) & (knots < until)]
    return float(
        _integrate(
            lambda x: of(model, x).ravel(),
            np.concatenate(([0.0], inside, [until])),
        )
    )


def _life_integral(part, until: float) -> float:
    """``M(until)``: the integral of the survival function to ``until``."""
    return _integral(part.reliability, _survival_at, until)


# -- run to failure ----------------------------------------------------------


@dataclass
class RunToFailure(_ResultMapping):
    """Running a part to failure: returned by
    [`run_to_failure`][repyability.run_to_failure].

    Attributes
    ----------
    mean_life : float
        The part's mean life.
    mean_replacement_time : float
        How long a replacement takes (0 for instant).
    failure_rate : float
        Failures per unit time in the long run, ``1 / (mean life + mean
        replacement time)``.
    availability : float
        The long-run share of time the part is working (1 where some parts
        never fail: sooner or later one of them is in).
    cost_rate : float or None
        The long-run cost a unit of time (the unplanned cost times the
        failure rate); None without an unplanned cost.
    """

    mean_life: float
    mean_replacement_time: float
    failure_rate: float
    availability: float
    cost_rate: Optional[float]


@owns_models
def run_to_failure(part) -> RunToFailure:
    """The long-run numbers for replacing a part only when it fails.

    Parameters
    ----------
    part : NonRepairable
        The part: its life, the time a replacement takes
        (``time_to_replace``) and, for a cost, its ``unplanned_cost``.

    Returns
    -------
    RunToFailure

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import NonRepairable, run_to_failure
    >>> pump = NonRepairable(
    ...     surv.Exponential.from_params([0.002]), unplanned_cost=900.0
    ... )
    >>> numbers = run_to_failure(pump)
    >>> numbers.mean_life, numbers.cost_rate
    (500.0, 1.8)
    """
    check_part(part, "part")
    mean = _mean_life(part.reliability)
    ttr = _replacement_time(part)
    cycle = mean + ttr
    cost = getattr(part, "cu", None)
    return RunToFailure(
        mean,
        ttr,
        1.0 / cycle,
        1.0 if math.isinf(mean) and math.isfinite(ttr) else mean / cycle,
        None if cost is None else cost / cycle,
    )


# -- scheduled replacement ---------------------------------------------------


@dataclass
class ScheduledReplacement(_ResultMapping):
    """Replacing a part at a fixed age: returned by
    [`scheduled_replacement`][repyability.scheduled_replacement].

    Attributes
    ----------
    interval : float
        The replacement age.
    optimal : bool
        Whether it was chosen as the cheapest.
    basis : str
        ``"given"``, ``"cost"`` (the cheapest) or ``"target"`` (the
        longest age that keeps the failures within a limit).
    failure_probability : float
        The chance the part fails before it is replaced, ``1 - R(T)``.
    mean_cycle : float
        The mean time between replacements, planned or not.
    failure_rate : float
        Failures per unit time, ``(1 - R(T)) / M(T)``.
    replacement_rate : float
        Planned replacements per unit time, ``R(T) / M(T)``.
    cost_rate : float or None
        The long-run cost a unit of time; None for a part without
        planned and unplanned costs (a limit needs none).
    run_to_failure_cost_rate : float or None
        The cost rate with no scheduled replacement.
    saving_rate : float or None
        ``run_to_failure_cost_rate - cost_rate``: positive, the schedule
        pays.
    worth_it : bool or None
        Whether the schedule costs less than running to failure.
    """

    interval: float
    optimal: bool
    basis: str
    failure_probability: float
    mean_cycle: float
    failure_rate: float
    replacement_rate: float
    cost_rate: Optional[float]
    run_to_failure_cost_rate: Optional[float]
    saving_rate: Optional[float]
    worth_it: Optional[bool]


@owns_models
def scheduled_replacement(
    part,
    interval=None,
    *,
    target_failure_probability=None,
    target_failure_rate=None,
) -> ScheduledReplacement:
    """The numbers for replacing a part at a fixed age, planned and
    unplanned, against running it to failure.

    In plain terms: replace the part when it reaches age ``interval``, or
    sooner if it fails. How often does it fail, how often is it replaced
    on schedule, what does it cost a unit of time, and is that less than
    waiting for failures? Without an ``interval`` the age is the longest
    that keeps the failures within the limits given (a failure mode with
    safety or environmental consequences, which has a tolerable risk
    rather than a cost to trade), or else the cheapest (see
    [`optimal_replacement_policy`][repyability.NonRepairable.optimal_replacement_policy]).
    Exact. Replacements take no time.

    Parameters
    ----------
    part : NonRepairable
        The part. Its planned and unplanned costs are needed for the
        cheapest age, and give the costs whenever they are set (without
        them the costs are None).
    interval : float, optional
        The replacement age, more than 0. By default the longest meeting
        the limits, or with none the cheapest.
    target_failure_probability : float, optional
        The most the chance of a failure in each cycle may be, ``1 -
        R(T)``: the age is the life's quantile at it. More than 0 and
        less than 1.
    target_failure_rate : float, optional
        The most the failures per unit time may be in the long run, ``(1
        - R(T)) / M(T)``: the age is the longest at which they are
        within it. More than 0. With both limits, the age meets both.

    Returns
    -------
    ScheduledReplacement
        With ``basis`` ``"given"``, ``"target"`` or ``"cost"``; at a
        limit, ``failure_probability`` and ``failure_rate`` are the risk
        at the age found.

    Raises
    ------
    ValueError
        If the costs are not set for the cheapest age; the interval or a
        limit is out of range, an interval is given with a limit, or
        replacing never pays and no interval is given (``interval`` is
        then ``inf`` in the result of ``optimal_replacement_policy``).
        With a limit: if running to failure already meets it (no
        replacement is needed for it), or no age meets it (a hazard that
        falls, or a limit below what any age gives), each saying so.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import NonRepairable, scheduled_replacement
    >>> bearing = NonRepairable(
    ...     surv.Weibull.from_params([365.0, 2.0]),
    ...     planned_cost=150.0,
    ...     unplanned_cost=400.0,
    ... )
    >>> plan = scheduled_replacement(bearing, 250.0)
    >>> round(plan.failure_probability, 4), round(plan.cost_rate, 4)
    (0.3745, 1.1286)
    >>> best = scheduled_replacement(bearing)
    >>> round(best.interval), best.optimal, best.worth_it
    (298, True, True)

    A seal whose failure has safety consequences, failing at most once
    in 10,000 hours, or with a chance of at most 1% in each cycle:

    >>> seal = NonRepairable(surv.Weibull.from_params([5000.0, 3.0]))
    >>> plan = scheduled_replacement(seal, target_failure_rate=1e-4)
    >>> round(plan.interval, 1), round(plan.failure_probability, 4)
    (3721.6, 0.3379)
    >>> plan = scheduled_replacement(seal, target_failure_probability=0.01)
    >>> round(plan.interval, 1), plan.basis
    (1079.0, 'target')
    """
    check_part(part, "part")
    limited = (
        target_failure_probability is not None
        or target_failure_rate is not None
    )
    if limited and interval is not None:
        raise ValueError(
            "Give an interval or a limit (target_failure_probability, "
            "target_failure_rate), not both: a limit chooses the interval."
        )
    if limited:
        interval = _target_age(
            part, target_failure_probability, target_failure_rate
        )
        basis = "target"
    elif interval is None:
        part._require_costs()
        policy = part.optimal_replacement_policy()
        if not math.isfinite(policy.interval):
            raise ValueError(
                "Replacing this part on a schedule never pays (its cost "
                "rate is lowest running it to failure): give an interval "
                "to cost one anyway."
            )
        interval = policy.interval
        basis = "cost"
    else:
        basis = "given"
    interval = checks.finite(interval, "interval", strict=True)
    survival = float(_survival_at(part.reliability, interval))
    cycle = _life_integral(part, interval)
    failures = _failed_by(part.reliability, interval)
    cost = rtf = saving = worth = None
    if hasattr(part, "cp") and hasattr(part, "cu"):
        cost = (part.cp * survival + part.cu * failures) / cycle
        rtf = float(part._run_to_failure_rate())
        saving = rtf - cost
        worth = bool(cost < rtf)
    return ScheduledReplacement(
        interval,
        basis == "cost",
        basis,
        failures,
        cycle,
        failures / cycle,
        survival / cycle,
        cost,
        rtf,
        saving,
        worth,
    )


#: The ages first looked at for the longest meeting a limit on the
#: failure rate: this many, evenly in the log down to this fraction of the
#: age past which none can.
_RATE_SPAN = 1e-12
_RATE_POINTS = 401


def _target_age(part, probability, rate) -> float:
    """The longest replacement age whose chance of a failure in a cycle
    is at most ``probability`` and whose failures per unit time are at
    most ``rate`` (either may be None)."""
    ages = []
    if probability is not None:
        ages.append(_age_for_probability(part, probability))
    if rate is not None:
        ages.append(_age_for_rate(part, rate))
    return min(ages)


def _failed_by(model, age: float) -> float:
    return float(_failed_at(model, [age])[0])


def _age_for_probability(part, probability) -> float:
    """``T = F^-1(p)``: ``F`` rises with the age, so the longest age
    within ``p``, the last number with ``F(T) <= p`` (``last_within``)."""
    from repyability.rbd._model_utils import never_fails

    p = checks.finite(probability, "target_failure_probability", strict=True)
    if p >= 1.0:
        raise ValueError(
            "target_failure_probability is a probability, less than 1; "
            f"got {probability!r}."
        )
    model = part.reliability
    most = 1.0 - never_fails(model)
    if most <= p:
        raise ValueError(
            f"The part fails with a chance of at most {most:g} at any age, "
            f"within the limit of {p:g}: running it to failure meets it, "
            "and no replacement age is needed for it."
        )
    at_start = _failed_by(model, 0.0)
    if at_start >= p:
        raise ValueError(
            f"The part has failed by age 0 with a chance of {at_start:g}, "
            f"at or above the limit of {p:g}: no replacement age meets it."
        )

    def within(age: float) -> bool:
        return _failed_by(model, age) <= p

    # Every number at or above 0: 64 halvings at most.
    return last_within(within, 0.0, float(np.finfo(float).max))


def _age_for_rate(part, rate) -> float:
    """The longest ``T`` with ``F(T) / M(T)`` at most ``rate``.

    In the long run the rate falls to ``1 / MTTF``; within it, running to
    failure meets the limit. Above it, ``F(T) / M(T) > F(T) / MTTF``, so
    no age past ``F^-1(rate MTTF)`` meets the limit, and the longest that
    does is the last crossing below that age. The rate is looked at on a
    grid of ages; each dip the grid shows is followed to its least (by
    the derivative's sign, that of ``h M - F``, a dip is where the hazard
    crosses the limit from below), and a rate still falling at the
    grid's first age is followed towards 0. The crossing after the last
    age within the limit is then halved down to the last bits, keeping
    an age within it, so the age returned meets the limit.
    """
    from repyability.rbd._mean_lifetime import _integrate
    from repyability.rbd._model_utils import model_mean

    r = checks.finite(rate, "target_failure_rate", strict=True)
    model = part.reliability
    mean = model_mean(model)
    if not (math.isfinite(mean) and r * mean < 1.0):
        raise ValueError(
            f"The part fails at {1.0 / mean:g} a unit of time in the long "
            f"run when it is run to failure, within the limit of {r:g}: no "
            "replacement age is needed for it."
        )
    at_start = _failed_by(model, 0.0)
    if at_start >= r * mean:
        raise ValueError(
            f"The part has failed by age 0 with a chance of {at_start:g}, "
            "so its failures stay above the limit of "
            f"{r:g} a unit of time at every replacement age (they are at "
            "least that chance over the mean life): no age meets it."
        )
    end = float(np.ravel(model.qf(r * mean))[0])
    if not (math.isfinite(end) and end > 0.0):
        raise NotImplementedError(
            f"The life's quantile at {r * mean:g} is {end!r}: the ages "
            "that could meet the limit cannot be found from it, "
            "and RePyability has no other way to it yet."
        )

    def excess(age: float) -> float:
        return _failed_by(model, age) / _life_integral(part, age) - r

    def survival(x):
        return _survival_at(model, x).ravel()

    ages = end * np.logspace(math.log10(_RATE_SPAN), 0.0, _RATE_POINTS)
    edges = np.concatenate(([0.0], ages))
    cycles = np.cumsum(
        [_integrate(survival, edges[i : i + 2]) for i in range(len(ages))]
    )
    failed = np.array([_failed_by(model, a) for a in ages])
    rates = failed / cycles
    within = [i for i in np.flatnonzero(rates <= r) if excess(ages[i]) <= 0]
    found = (
        [(ages[within[-1]], None)]
        if within
        else _within_a_dip(excess, ages, rates)
    )
    if not found:
        least = int(np.argmin(rates))
        raise ValueError(
            "No replacement age keeps the failures within "
            f"{r:g} a unit of time: the least found is "
            f"{rates[least]:g}, at age {ages[least]:g}. A hazard that "
            "falls, or a limit below what any age gives, is not met by "
            "replacing on age."
        )
    low, _ = found[-1]
    # The first grid age past it above the limit (``end`` is, but for
    # rounding: then it is the age).
    for high in ages[ages > low]:
        if excess(high) > 0.0:
            break
        low = high
    else:
        return float(low)
    return last_within(lambda age: excess(age) <= 0.0, low, high)


def _within_a_dip(excess, ages, rates) -> list:
    """Ages within the limit the grid did not show: in each dip (a grid
    age with its neighbours' rates no lower), the least of the rate
    between them; and, where the rate falls to the grid's first age,
    ages ever nearer 0. Each found as ``(age, None)``."""
    found = []
    if rates[0] <= rates[1]:
        age = ages[0]
        while age > 0.0:
            age *= 1e-3
            value = excess(age)
            if value <= 0.0:
                found.append((age, None))
                break
            if not math.isfinite(value) or value >= excess(age * 1e3):
                break
    for i in range(1, len(ages) - 1):
        if rates[i] <= rates[i - 1] and rates[i] <= rates[i + 1]:
            least = minimize_scalar(
                lambda g: excess(math.exp(g)),
                bounds=(math.log(ages[i - 1]), math.log(ages[i + 1])),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if least.fun <= 0.0:
                found.append((math.exp(least.x), None))
    return found


# -- failure finding ---------------------------------------------------------


@dataclass
class FailureFinding(_ResultMapping):
    """Testing a hidden failure: returned by
    [`failure_finding`][repyability.failure_finding] and
    [`optimal_failure_finding_interval`][repyability.optimal_failure_finding_interval].

    Attributes
    ----------
    interval : float
        The time between tests; ``inf`` where testing never pays, the
        other numbers then those of leaving the device failed (see
        [`optimal_failure_finding_interval`][repyability.optimal_failure_finding_interval]).
    basis : str
        ``"given"``, ``"target"`` (the longest interval meeting the
        target) or ``"cost"`` (the cheapest).
    mean_unavailability : float
        The average chance the device cannot act when it is needed: that
        it is failed, or off line for a test (``test_unavailability``).
        For a device that is tested it is ``(failures_found_rate +
        failures_shown_rate) * mean_time_to_find + test_unavailability``;
        for one that never is, and whose demands do not show a failure,
        the share of units that ever fail.
    mean_time_to_find : float
        The mean time a failure stays hidden before a test finds it (to
        that test's start, where tests take time) or a demand shows it,
        leaving out the tests that miss it in between; ``inf`` for a
        device never tested whose demands show nothing. Undefined
        (``nan``) where no failure is ever found: a device every test
        leaves as new, tested before it can fail.
    failures_found_rate : float
        Failures the tests find per unit time.
    tests_rate : float
        Tests per unit time.
    multiple_failure_rate : float or None
        Demands met by a device that cannot act per unit time (the demand
        rate times the mean unavailability); None without a demand rate.
    cost_rate : float or None
        Tests, repairs and the consequence of multiple failures a unit of
        time; None without prices.
    test_duration : float
        How long each test takes the device off line.
    renewed_at_test : bool
        Whether every test leaves the device as new, whatever it finds.
    test_unavailability : float
        The tests' own share of the mean unavailability: the share of the
        time the device is off line for one, ``test_duration /
        interval``.
    uncertainty : dict or None
        How sure the interval is, where that was asked (``uncertainty=``
        of
        [`optimal_failure_finding_interval`][repyability.optimal_failure_finding_interval]),
        else None: the spread of the interval and of each number above
        that is worked out, by its name, each an
        [`UncertaintyResult`][repyability.UncertaintyResult]. Each draw is
        a life that the data allow, with the interval found for that life
        and the numbers at it; the ``i``-th sample of every number is of
        the same draw. An ``interval`` of ``inf`` is a draw that needs no
        testing or for which testing never pays, and the share of those is
        ``np.mean(np.isinf(result.uncertainty["interval"].samples))``.
        One of ``nan`` is a draw with no interval to give: ``undefined``
        counts them, and the summaries are over the others.
    coverage : float
        The share of failures a test can see.
    demands_reveal : bool
        Whether a demand that meets the device failed shows the failure,
        which is then repaired.
    failures_shown_rate : float
        Failures the demands show per unit time (with
        ``demands_reveal``).
    """

    interval: float
    basis: str
    mean_unavailability: float
    mean_time_to_find: float
    failures_found_rate: float
    tests_rate: float
    multiple_failure_rate: Optional[float]
    cost_rate: Optional[float]
    test_duration: float = 0.0
    renewed_at_test: bool = False
    test_unavailability: float = 0.0
    # Not compared: two results are equal by their numbers.
    uncertainty: Optional[Mapping[str, UncertaintyResult]] = field(
        default=None, compare=False
    )
    coverage: float = 1.0
    demands_reveal: bool = False
    failures_shown_rate: float = 0.0


class _Tests(NamedTuple):
    """How a device's failures come to be seen: a test takes it off line
    for ``duration``, leaves it as new whatever it finds where
    ``renewed``, and sees the share ``coverage`` of failures; demands show
    one at the rate ``reveal`` (0 where only a test finds a failure)."""

    duration: float
    renewed: bool
    coverage: float
    reveal: float


class _NoInterval(ValueError):
    """No test interval meets the target."""


class _NoTesting(ValueError):
    """The device meets the target however rarely it is tested."""


def _tested(part, tau: float, how: _Tests) -> tuple:
    """``(U, failures found by tests, failures shown by demands, mean time
    each lies hidden)`` of a device tested every ``tau``, the failures per
    unit of time: see the module's notes. One never tested (``tau`` of
    ``inf``) fails, if it is one that ever does, and stays failed until a
    demand shows it."""
    model = part.reliability
    if math.isinf(tau) and how.reveal > 0.0:
        hidden = 1.0 / how.reveal
        cycle = _finite_mean(model) + hidden
        return hidden / cycle, 0.0, 1.0 / cycle, hidden
    if math.isinf(tau):
        from repyability.rbd._model_utils import never_fails

        return 1.0 - never_fails(model), 0.0, 0.0, math.inf
    service, by_tests = tau - how.duration, 1.0
    if how.renewed:
        failed, cycle = _renewed_unavailability(part, service)
        hidden = failed * cycle
    else:
        failed, cycle = _unavailability(part, service)
        hidden = cycle - _mean_life(model)
    if how.reveal > 0.0:
        from ._finding_cycle import time_hidden

        mean = _mean_life(model)
        hidden, by_tests = time_hidden(
            model, hidden, service, how.reveal, how.coverage
        )
        cycle = mean + hidden
        failed = hidden / cycle
    share = service / tau
    return (
        how.duration / tau + share * failed,
        by_tests * share / cycle,
        how.reveal * share * failed,
        hidden,
    )


def _renewed_unavailability(part, tau: float) -> tuple:
    """``(U, mean time between failures found)`` of a device as new after
    every test, one every ``tau`` in no time."""
    from repyability.rbd._common import _constant_rate

    model = part.reliability
    if _constant_rate(model) is not None:  # it does not age
        return _unavailability(part, tau)
    found = _failed_by(model, tau)
    failed = _integral(model, _failed_at, tau) / tau
    return failed, tau / found if found > 0.0 else math.inf


def _unavailability(part, tau: float) -> tuple:
    """``(U, mean cycle)`` of a device that keeps its age, tested every
    ``tau`` in no time: see the module's notes. A unit dead on arrival is
    found by the next test, so a cycle has one test more for each test a
    unit survives to, and one at least."""
    from repyability.rbd._common import _constant_rate

    mean = _finite_mean(part.reliability)
    rate = _constant_rate(part.reliability)
    if rate is not None:
        x = rate * tau
        decay = -math.expm1(-x)
        return _exponential_unavailability(x), tau / decay
    chunk, total, j = 4096, _failed_by(part.reliability, 0.0), 0
    while True:
        times = (j + np.arange(chunk)) * tau
        values = _survival_at(part.reliability, times)
        total += float(values.sum())
        j += chunk
        tail = _tail(part, tau, j * tau, float(values[-1]), total, mean)
        if tail is not None:
            total += tail
            break
        if j >= _MAX_TESTS:
            raise NotImplementedError(
                "The tests are so much shorter than the device's life "
                f"({tau:g} against a mean of {mean:g}) that the sum over "
                "them is too long: test less often, or, for the best "
                "interval, give a larger target_unavailability or "
                "target_multiple_failure_rate."
            )
        chunk = min(2 * chunk, 4_000_000)
    cycle = tau * total
    return 1.0 - mean / cycle, cycle


def _exponential_unavailability(x: float) -> float:
    """``1 - (1 - exp(-x)) / x``, ``x`` the rate times the interval: by
    its series where it is small (the difference cancels there), else as
    written."""
    if x >= 0.1:
        return 1.0 - (-math.expm1(-x)) / x
    # (x - (1 - e^-x)) / x = sum over n >= 2 of (-1)^n x^(n-1) / n!
    total, term, n = 0.0, x / 2.0, 2
    while abs(term) > 1e-17 * abs(total) or n == 2:
        total += term
        n += 1
        term *= -x / n
    return total


def _tail(part, tau, start, last, total, mean):
    """What the survival's terms from ``start`` on add to ``total``, once
    it is known to well within the unavailability; else None. The
    survival falls, so they add between ``A``, the integral of ``R``
    from ``start`` on over ``tau``, and ``A`` plus the last term; the
    middle is taken, half the last term from either, and it is known
    once that is a rounding of the unavailability ``1 - mean / (tau
    total)``."""
    if last == 0.0:  # every life has ended
        return 0.0
    if last > 1e-3 * total:
        return None
    so_far = 1.0 - mean / (tau * total)
    if not (so_far > 0.0 and 0.5 * last <= _TAIL * so_far * total):
        return None
    life = part.reliability
    # Pieces between the times by which all but 10^-k of lives end, out
    # to 1e-300 (from the survival's side, isf, where the life has it, so
    # a heavy tail is followed), past which nothing is left to count.
    shares = 10.0 ** -np.concatenate(
        (np.arange(1.0, 20.0), np.arange(20.0, 301.0, 10.0))
    )
    inverse = getattr(life, "isf", None)
    if callable(inverse):
        knots = np.ravel(np.asarray(inverse(shares), dtype=float))
    else:
        knots = np.ravel(np.asarray(life.qf(1.0 - shares), dtype=float))
    knots = np.unique(knots[np.isfinite(knots) & (knots > start)])
    edges = np.concatenate(([start], knots, [np.inf]))
    survival = _survival_at(life, edges[:-1])
    # The last piece, to infinity, past the time by which all but 1e-300
    # of lives end (to that time's rounding), is far below what is asked
    # of it, whatever quad says of its last digits.
    ended = survival[-1] < 1e-299
    # A piece holds at most the survival it starts with, over its length:
    # one that cannot change the sum it is added to is not integrated.
    most = np.append(survival[:-1] * np.diff(edges[:-1]), np.inf)
    if ended and total + (np.sum(most[:-1]) / tau + 0.5 * last) == total:
        return 0.0
    rest = 0.0
    for lo, hi, held in zip(edges[:-1], edges[1:], most):
        if rest + held == rest:
            continue
        with warnings.catch_warnings():
            if ended and not np.isfinite(hi):
                warnings.simplefilter("ignore", IntegrationWarning)
            rest += quad(
                lambda x: float(_survival_at(life, x)),
                lo,
                hi,
                # Well within what the unavailability needs of it.
                epsabs=1e-3 * _TAIL * so_far * total * tau / len(edges),
                epsrel=1e-10,
                limit=200,
            )[0]
    return rest / tau + 0.5 * last


def _check_protective(part) -> None:
    check_part(part, "protective")
    require_life(part, "failure finding needs")


def _prices(test_cost, repair_cost, consequence_cost, demand_rate):
    test = checks.finite(test_cost, "test_cost")
    repair = checks.finite(repair_cost, "repair_cost")
    consequence = checks.finite(consequence_cost, "consequence_cost")
    demand = (
        None
        if demand_rate is None
        else checks.finite(demand_rate, "demand_rate")
    )
    if consequence > 0.0 and demand is None:
        raise ValueError(
            "A consequence_cost needs the demand_rate: how often the "
            "device is needed."
        )
    return test, repair, consequence, demand


def _coverage(share) -> float:
    if not (checks.is_number(share) and 0.0 < float(share) <= 1.0):
        raise ValueError(
            "coverage must be the share of failures a test can see, more "
            f"than 0 and at most 1; got {share!r}."
        )
    return float(share)


def _how_tested(
    part, test_duration, renewed_at_test, coverage, demands_reveal, demand
) -> _Tests:
    duration = checks.finite(test_duration, "test_duration")
    for name, value in (
        ("renewed_at_test", renewed_at_test),
        ("demands_reveal", demands_reveal),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be True or False; got {value!r}.")
    coverage = _coverage(coverage)
    if demands_reveal and not demand:
        raise ValueError(
            "demands_reveal=True needs the demand_rate, more than 0: how "
            "often a demand comes to show a failure."
        )
    if coverage < 1.0 and not demands_reveal:
        raise ValueError(
            "With a coverage below 1 a failure that no test sees must show "
            "some other way, or the device ends up failed for good: give "
            "demands_reveal=True and the demand_rate if a demand shows it. "
            "(Where a full test finds it, every so often, the device is a "
            'tested component of a RepairableRBD: its "inspection" takes '
            'the "coverage" and the "full_test".)'
        )
    if renewed_at_test and demands_reveal:
        raise NotImplementedError(
            "A device that every test leaves as new, and whose demands show "
            "its failures, is not worked out here: each interval is the "
            "same, so value one with failure_finding_window(device, "
            "[test_interval], test_interval, ...) from age 0."
        )
    reveal = demand if demands_reveal else 0.0
    return _Tests(duration, bool(renewed_at_test), coverage, reveal)


def _finding(part, tau, basis, how: _Tests, prices) -> FailureFinding:
    """The numbers at the interval ``tau``: ``how`` the device is tested
    and the ``prices`` (``_prices``)."""
    test, repair, consequence, demand = prices
    unavailability, found, shown, hidden = _tested(part, tau, how)
    multiple = None if demand is None else demand * unavailability
    cost = test / tau + repair * (found + shown)
    if multiple is not None:
        cost += consequence * multiple
    priced = test > 0.0 or repair > 0.0 or consequence > 0.0
    return FailureFinding(
        tau,
        basis,
        unavailability,
        hidden,
        found,
        1.0 / tau,
        multiple,
        cost if priced else None,
        how.duration,
        how.renewed,
        how.duration / tau,
        coverage=how.coverage,
        demands_reveal=how.reveal > 0.0,
        failures_shown_rate=shown,
    )


@owns_models
def failure_finding(
    protective,
    test_interval,
    *,
    test_cost=0.0,
    repair_cost=0.0,
    demand_rate=None,
    consequence_cost=0.0,
    test_duration=0.0,
    renewed_at_test=False,
    coverage=1.0,
    demands_reveal=False,
) -> FailureFinding:
    """The numbers for testing a hidden failure every ``test_interval``:
    how often the device is found failed when it is needed, and what the
    testing costs.

    In plain terms: a protective device (a relief valve, a trip) fails
    without anyone knowing, and the failure shows only when it is tested.
    If the protected event comes at random, how likely is it to find the
    device failed, how often does that happen, and what does it cost to
    test? A test finds and repairs a failed device as new; one that has
    not failed carries on at its age, unless every test leaves the device
    as new (``renewed_at_test``). A test takes no time, unless it takes
    the device off line for a while (``test_duration``), and sees every
    failure, unless some are of a kind it misses (``coverage``) and wait
    for a demand to show them (``demands_reveal``). In the long run (see
    the module's notes): exact, but numerical where demands show failures
    and the life is not exponential.

    Parameters
    ----------
    protective : NonRepairable
        The device: its life (a failure is hidden) as a part. Its own
        costs are not used.
    test_interval : float
        The time between tests, more than 0.
    test_cost : float, optional
        What a test costs, by default 0.
    repair_cost : float, optional
        What repairing a failure found costs, by default 0.
    demand_rate : float, optional
        How often the protected event comes, per unit time.
    consequence_cost : float, optional
        What a demand met by a failed device costs (needs
        ``demand_rate``), by default 0.
    test_duration : float, optional
        How long each test takes the device off line, less than the
        ``test_interval``; by default 0. The convention is that of a
        tested component of a [`RepairableRBD`][repyability.RepairableRBD]
        (its inspection's ``"duration"``): a test starts at every multiple
        of the interval, the device can neither act nor age while it is
        tested, and one found failed is back, as new, when the test is
        over. A demand during a test is met by a device that cannot act:
        it counts in the unavailability, the multiple failures and their
        cost.
    renewed_at_test : bool, optional
        Whether every test leaves the device as new, whatever it finds: a
        valve overhauled at each test, or swapped for an overhauled one
        (its price goes in the ``test_cost``; the ``repair_cost`` is what
        a failure found costs besides). By default False: a device found
        working keeps its age.
    coverage : float, optional
        The share of failures a test can see, more than 0 and at most 1;
        by default 1. One it cannot see is of a kind no test finds, and
        waits for a demand to show it, so a coverage below 1 needs
        ``demands_reveal=True``.
    demands_reveal : bool, optional
        Whether a demand that meets the device failed shows the failure,
        which is repaired as new then, at ``repair_cost`` (needs a
        ``demand_rate``). By default False: only a test finds a failure.
        A demand during a test shows nothing, as the device is off line.

    Returns
    -------
    FailureFinding

    Raises
    ------
    NotImplementedError
        If the sum over the tests is too long to take: a device that
        keeps its age, with a mean life that is infinite, or millions of
        test intervals. One renewed at each test needs no such sum. With
        ``demands_reveal``, a device every test leaves as new, and tests
        too far apart for the grid it is worked out on.
    ValueError
        If an argument is out of range: a ``test_duration`` at or above
        the ``test_interval``, say, which never has the device in
        service, or a ``consequence_cost`` without a ``demand_rate``. If
        nothing shows the failures the tests miss (a ``coverage`` below 1
        without ``demands_reveal``).

    Examples
    --------
    A relief valve failing hidden at 0.001 a year, tested every 2 years, the
    protected event coming once in 50 years:

    >>> import surpyval as surv
    >>> from repyability import NonRepairable, failure_finding
    >>> valve = NonRepairable(surv.Exponential.from_params([0.001]))
    >>> result = failure_finding(valve, 2.0, demand_rate=0.02)
    >>> round(result.mean_unavailability, 6)
    0.000999
    >>> round(result.multiple_failure_rate * 1e5, 3)
    1.999

    A trip that is off line for 8 hours at each proof test, one every six
    months, and a relief valve overhauled at every test, one every two
    years, whatever the test finds:

    >>> trip = NonRepairable(surv.Weibull.from_params([200_000.0, 2.0]))
    >>> result = failure_finding(trip, 4380.0, test_duration=8.0)
    >>> round(result.mean_unavailability, 5)
    0.01399
    >>> round(result.test_unavailability, 5)
    0.00183
    >>> valve = NonRepairable(surv.Weibull.from_params([40_000.0, 2.5]))
    >>> kept = failure_finding(valve, 17_520.0)
    >>> renewed = failure_finding(valve, 17_520.0, renewed_at_test=True)
    >>> round(kept.mean_unavailability, 3)
    0.198
    >>> round(renewed.mean_unavailability, 3)
    0.035

    A trip whose test sees 9 failures in 10, the rest found out by the
    next demand, one every five years or so:

    >>> trip = NonRepairable(surv.Exponential.from_params([0.05]))
    >>> result = failure_finding(
    ...     trip, 1.0, demand_rate=0.2, coverage=0.9, demands_reveal=True
    ... )
    >>> round(result.mean_unavailability, 4)
    0.0442
    >>> round(failure_finding(trip, 1.0).mean_unavailability, 4)
    0.0246
    """
    _check_protective(protective)
    tau = checks.finite(test_interval, "test_interval", strict=True)
    prices = _prices(test_cost, repair_cost, consequence_cost, demand_rate)
    how = _how_tested(
        protective,
        test_duration,
        renewed_at_test,
        coverage,
        demands_reveal,
        prices[-1],
    )
    if how.duration >= tau:
        raise ValueError(
            f"test_duration must be less than the test_interval ({tau:g}), "
            "or the device is never in service between tests; got "
            f"{test_duration!r}."
        )
    return _finding(protective, tau, "given", how, prices)


def _longest(part, target: float, how: _Tests) -> float:
    """The longest test interval that keeps the mean unavailability
    within ``target``."""
    never, _, _, wait = _tested(part, math.inf, how)
    if never <= target:
        raise _NoTesting(
            (
                f"The device fails with a chance of at most {never:g} at any "
                "age"
                if math.isinf(wait)
                else "Never tested, and its failures shown by its demands, "
                f"the device is failed {never:g} of the time"
            )
            + f", within the target of {target:g}: it needs no testing for "
            "it."
        )
    if how.coverage < 1.0:
        # However often it is tested, the failures no test sees wait for a
        # demand.
        unseen = 1.0 - how.coverage
        least = unseen * never / (1.0 - how.coverage * never)
        if least >= target:
            raise _NoInterval(
                f"The failures that no test sees, {unseen:.4g} of them, each "
                f"wait for a demand, which keeps the device failed {least:g} "
                "of the time however often it is tested: no test interval "
                f"keeps the mean unavailability within {target:g}."
            )

    def within(tau: float) -> bool:
        return _tested(part, tau, how)[0] <= target

    if how.renewed:
        ends = _past_quantile(part, target, how.duration, within)
    else:
        ends = _from_above(part, target, how, never)
    if ends is None:
        least = _cheapest(part, how, (0.0, 0.0, 1.0, 1.0))
        if least.mean_unavailability > target:
            raise _NoInterval(
                "No test interval keeps the mean unavailability within "
                f"{target:g}: with the device off line for "
                f"{how.duration:g} at each test, the least is "
                f"{least.mean_unavailability:g}, testing it every "
                f"{least.interval:g}."
            )
        ends = least.interval, 2.0 * least.interval
    return last_within(within, *ends)


def _past_quantile(part, target: float, duration: float, within):
    """``(low, high)`` about the longest interval that meets ``target``
    for a device as new after every test: ``low`` meets it and ``high``
    does not. None where no interval does.

    The target is met where ``d + integral_0^s F - target (s + d)`` is at
    most 0. Its derivative in ``s`` is ``F(s) - target``, so it is least
    at the life's quantile at the target: met there or nowhere, and past
    it up to one interval."""
    model = part.reliability
    at_start = _failed_by(model, 0.0)
    if at_start >= target:
        raise _NoInterval(
            f"A device is dead on arrival with a chance of {at_start:g}, "
            f"at or above the target of {target:g}, and stays so until the "
            "next test: no test interval meets it."
        )
    low = float(np.ravel(model.qf(target))[0]) + duration
    if not within(low):
        return None
    high = 2.0 * low
    while within(high):
        low, high = high, 2.0 * high
    return low, high


def _from_above(part, target: float, how: _Tests, never: float):
    """``(low, high)`` about the longest interval that meets ``target``
    for a device that keeps its age, failed ``never`` of the time if it is
    never tested: ``low`` meets it and ``high`` does not. None where none
    is found.

    A life that ends in a narrow range of ages gives the unavailability
    several dips, so the search comes down from above. The time the
    device works between two tests, ``tau (1 - U(tau)) = MTTF / sum R(j
    s)``, never falls as the tests are put further apart, and is a mean
    life at most: no interval above ``MTTF / (1 - target)`` meets the
    target and, below an interval ``b``, none above ``b (1 - U(b)) / (1 -
    target)``. Nor does one after which a failure waits for the next test
    longer than the target allows, ``MTTF target / (1 - target)`` on
    average (``_waits_longer``). Each step is down to there, or by
    ``_STEP`` where that is less, and a dip between three steps is
    followed to its least. Below ``duration / target`` the tests alone
    are above the target.

    Where demands show failures too, the time worked between two tests is
    not held to a mean life, but it still never falls: with the lives and
    the waits for a demand laid end to end, each interval takes the device
    on by its length, and by what is left of a wait a test cuts short, so
    after any number of tests it is the further on the longer they are. A
    test finds at most the share of failures it sees, so ``U`` is at least
    ``never (1 - coverage MTTF / s)``, ``s`` in service between two: no
    longer interval meets the target than that has it."""
    duration = how.duration

    def unavailability(tau: float) -> float:
        return _tested(part, tau, how)[0]

    mean = _finite_mean(part.reliability)
    if how.reveal > 0.0:
        tau = how.coverage * mean / (1.0 - target / never) + duration
    else:
        most = mean / (1.0 - target)
        waits = _waits_longer(part.reliability, target * most)
        tau = min(most, waits + duration)
    taus, values = [2.0 * tau], [1.0]  # above the target there: 1 at most
    while tau * target >= duration:
        taus.append(tau)
        values.append(unavailability(tau))
        if values[-1] <= target:
            return tau, taus[-2]
        if len(taus) > 2 and values[-3] >= values[-2] <= values[-1]:
            dip = minimize_scalar(
                lambda g: unavailability(math.exp(g)),
                bounds=(math.log(tau), math.log(taus[-3])),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if dip.fun <= target:
                return math.exp(dip.x), taus[-3]
        tau *= min((1.0 - values[-1]) / (1.0 - target), 1.0 - _STEP)
    return None


def _waits_longer(model, wait: float) -> float:
    """A time between tests past which a failure waits for the next test
    longer than ``wait`` on average, however much further apart they are:
    ``inf`` where none is known.

    In each interval between two tests the density of the life is on
    average no more over the last ``u`` than over the whole and ``1 - u /
    tau`` of its rise within the interval. So, with ``V`` its rise past
    age 0 in all (the height of its peak, where it has one), the share of
    failures less than ``u`` before a test is at most ``u / tau + u (1 - u
    / tau) V``, and the mean wait, the integral of the rest, at least
    ``tau / 2 (R(0) - tau V / 3)`` up to an interval of ``R(0) / V``, and
    no less for a longer one. ``V`` is that of the mean densities between
    the ages of ``_SHARES`` of the lives, doubled for what those miss."""
    from repyability.rbd._model_utils import MODEL_ERRORS

    dead = _failed_by(model, 0.0)
    alive = 1.0 - dead
    shares = dead + alive * _SHARES
    try:
        ages = np.ravel(np.asarray(model.qf(shares), dtype=float))
    except MODEL_ERRORS:
        return math.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.diff(shares, prepend=dead) / np.diff(ages, prepend=0.0)
    if not np.all(np.isfinite(density)):  # many lives of one length
        return math.inf
    rise = 2.0 * float(np.sum(np.maximum(np.diff(density), 0.0)))
    if rise * wait >= alive**2 / 3.0:
        return math.inf
    root = math.sqrt(0.25 * alive**2 - rise * wait / 1.5)
    return wait / (0.25 * alive + 0.5 * root)


def _cheapest(part, how, prices) -> FailureFinding:
    """The numbers at the cheapest interval: the cost rate at times in
    service between tests (``_looked_at``), then between the neighbours
    of each one that is no dearer than they are."""
    duration = how.duration

    def at(log_service: float) -> FailureFinding:
        tau = math.exp(log_service) + duration
        return _finding(part, tau, "cost", how, prices)

    def rate(log_service: float) -> float:
        return at(log_service).cost_rate  # type: ignore[return-value]

    scale = _typical_life(part.reliability)
    test, _, consequence, demand = prices
    price = test + consequence * demand * duration
    points, values = _looked_at(rate, scale, price, how)
    beside = np.pad(values, 1, constant_values=np.inf)
    dips = np.flatnonzero((values <= beside[:-2]) & (values <= beside[2:]))
    i = int(np.argmin(values))
    best, least = points[i + 1], values[i]
    for j in dips:
        refined = minimize_scalar(
            rate,
            bounds=(points[j], points[j + 2]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if refined.fun <= least:
            best, least = refined.x, refined.fun
    return at(best)


def _looked_at(rate, scale: float, price: float, how: _Tests) -> tuple:
    """``(points, values)``: the cost ``rate`` at logs of times in service
    between tests, in order, and the points with one more at each end.

    They come down from 20 typical lives, or from where the cost no
    longer falls as the tests are put further apart. A life that ends in a
    narrow range of ages gives the cost dips near its mean over 1, 2, 3,
    ..., so the points are a fifth of a test a life apart, to 25 tests a
    life, and then even in the log: a life narrow enough to have dips
    still (a Weibull shape of 100, say) may then be given one beside the
    lowest, within 0.1% of its cost. They end where the tests alone cost
    more than the best found: each costs ``price``, the demands met
    during it included.

    Where demands show failures, tests 20 lives apart or more each save
    the same, so there the cost only goes on towards never testing's, which
    ``_best`` has: nothing further apart is looked at."""
    top = math.log(20.0 * scale)
    beyond = top if how.reveal > 0.0 else top + math.log(2.0)
    while rate(beyond) < rate(top):
        top, beyond = beyond, beyond + math.log(2.0)
    points, values = [beyond, top], [rate(top)]
    tests = scale / math.exp(top)
    while True:
        tests = tests + 0.2 if tests < 25.0 else 1.08 * tests
        points.append(math.log(scale / tests))
        if price >= min(values) * (scale / tests + how.duration):
            return np.array(points[::-1]), np.array(values[::-1])
        values.append(rate(points[-1]))


def _best(part, target: Optional[float], how, prices) -> FailureFinding:
    """The numbers at the longest test interval that meets ``target`` or,
    without one, at the cheapest: ``inf``, never to test, where no
    interval costs less."""
    if target is not None:
        tau = _longest(part, target, how)
        return _finding(part, tau, "target", how, prices)
    best = _cheapest(part, how, prices)
    never = _finding(part, math.inf, "cost", how, prices)
    assert best.cost_rate is not None and never.cost_rate is not None
    # The further apart the tests, the nearer the cost comes to never
    # testing's: a saving within the rounding of that is none.
    if best.cost_rate < never.cost_rate * (1.0 - 1e-9):
        return best
    return never


def _typical_life(model) -> float:
    """A life to size a search by: the mean or, where that is infinite,
    the median of the units that work at first and fail."""
    from repyability.rbd._model_utils import never_fails

    mean = _mean_life(model)
    if math.isfinite(mean):
        return mean
    share = 0.5 * (_failed_by(model, 0.0) + 1.0 - never_fails(model))
    return float(np.ravel(model.qf(share))[0])


@owns_models
@refuses_removed_names
def optimal_failure_finding_interval(
    protective,
    *,
    target_unavailability=None,
    target_multiple_failure_rate=None,
    test_cost=0.0,
    repair_cost=0.0,
    demand_rate=None,
    consequence_cost=0.0,
    test_duration=0.0,
    renewed_at_test=False,
    coverage=1.0,
    demands_reveal=False,
    uncertainty=None,
    n_draws=1000,
    seed=None,
) -> FailureFinding:
    """The failure-finding interval: the longest that keeps the mean
    unavailability, or the multiple failures, within a target, or else
    the cheapest.

    With a ``target_unavailability`` it is the longest interval whose mean
    unavailability does not exceed it (for an exponential life about
    ``2 * target / failure rate``). A ``target_multiple_failure_rate``
    (a demand met by a failed device, the tolerable rate people are
    given) is the same target on the mean unavailability, the limit over
    the ``demand_rate``. Without a target it minimises the cost rate of
    tests, repairs and the consequence of multiple failures, which needs
    a ``test_cost``, a ``demand_rate`` and a ``consequence_cost``.

    With a ``test_duration`` testing more often helps only so far: the
    tests themselves take the device off line, so its unavailability has
    a least value, and a target is met by a stretch of intervals (the
    longest is given) or by none (refused, naming the least). The demands
    that come during a test count in the cheapest interval, as if they
    were part of a test's price; the ``test_cost`` itself may then be 0.

    With a ``coverage`` below 1 testing more often helps only so far too:
    the failures no test sees wait for a demand (``demands_reveal=True``)
    however often the others are looked for, and a target below what they
    alone give is refused, saying what that is.

    The interval is only as sure as the device's life, which often rests
    on a few failures. With ``uncertainty="fit"`` it comes with its spread
    (``result.uncertainty``) over lives that the data behind the fit
    allow, each asked the same question by the same search.

    Parameters
    ----------
    protective : NonRepairable
        The device, as for
        [`failure_finding`][repyability.failure_finding].
    target_unavailability : float, optional
        The mean unavailability not to exceed, between 0 and 1.
    target_multiple_failure_rate : float, optional
        The multiple failures per unit time not to exceed, more than 0
        and less than the ``demand_rate``, which it needs. Not with a
        ``target_unavailability``.
    test_cost : float, optional
        As for [`failure_finding`][repyability.failure_finding].
    repair_cost : float, optional
        The companion of ``test_cost`` above.
    demand_rate : float, optional
        The companion of ``test_cost`` above.
    consequence_cost : float, optional
        The companion of ``test_cost`` above.
    test_duration : float, optional
        How long each test takes the device off line, as for
        [`failure_finding`][repyability.failure_finding].
    renewed_at_test : bool, optional
        Whether every test leaves the device as new, as for
        [`failure_finding`][repyability.failure_finding].
    coverage : float, optional
        The share of failures a test can see, as for
        [`failure_finding`][repyability.failure_finding].
    demands_reveal : bool, optional
        Whether a demand that meets the device failed shows the failure,
        as for [`failure_finding`][repyability.failure_finding].
    uncertainty : str, dict or list, optional
        What is known of how sure the device's life is, as for
        ``optimal_replacement_policy()`` of
        [`NonRepairable`][repyability.NonRepairable]: ``"fit"`` draws its
        parameters together from what its fit knows, ``{parameter name:
        distribution}`` draws those named, and a list of models is drawn
        from. The target, the prices and the test's time are held as
        given. By default None: the interval alone.
    n_draws : int, optional
        With ``uncertainty``, the number of draws, by default 1000. Each
        is a search of its own: so many take seconds for an exponential or
        a Weibull device, and minutes for most others.
    seed : int, optional
        With ``uncertainty``, seeds the draws: the same seed gives the
        same spread.

    Returns
    -------
    FailureFinding
        At the interval chosen, with ``basis`` ``"target"`` or ``"cost"``;
        at the cheapest, ``interval`` is ``inf`` if testing never pays:
        no interval costs less than leaving the device failed, whose
        numbers are given. With ``uncertainty``, the spread of each number
        as ``uncertainty``.

    Raises
    ------
    NotImplementedError
        As for [`failure_finding`][repyability.failure_finding], at an
        interval the search comes to.
    ValueError
        If neither a target nor all the prices a cost needs are given,
        both targets are given, a target is out of range, or a
        ``target_multiple_failure_rate`` comes without a ``demand_rate``.
        If the device needs no testing for a target, or, with a
        ``test_duration``, a ``coverage`` below 1 or ``renewed_at_test``,
        if no interval meets it (the message says the least unavailability
        there is). If the ``uncertainty`` cannot be drawn: ``"fit"``, of
        a life with no parameter covariance (one built with
        ``from_params``).

    Warns
    -----
    UserWarning
        With ``uncertainty``, if some draws have no interval (no interval
        meets the target for such a life, or it cannot be worked out): how
        many, and why.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import NonRepairable, optimal_failure_finding_interval
    >>> valve = NonRepairable(surv.Exponential.from_params([0.001]))
    >>> result = optimal_failure_finding_interval(
    ...     valve, target_unavailability=0.001
    ... )
    >>> round(result.interval, 1), result.basis
    (2.0, 'target')

    A trip demanded once in 10 years, failing at 0.001 a year, its
    demands meeting it failed at most once in 100,000 years:

    >>> trip = NonRepairable(surv.Exponential.from_params([0.001]))
    >>> result = optimal_failure_finding_interval(
    ...     trip, target_multiple_failure_rate=1e-5, demand_rate=0.1
    ... )
    >>> round(result.interval, 5), round(result.multiple_failure_rate, 9)
    (0.20001, 1e-05)

    A trip that each test takes off line for 8 hours, within 1%; and the
    least unavailability there is, from a target no interval meets:

    >>> trip = NonRepairable(surv.Weibull.from_params([200_000.0, 2.0]))
    >>> result = optimal_failure_finding_interval(
    ...     trip, target_unavailability=0.01, test_duration=8.0
    ... )
    >>> round(result.interval)
    2390
    >>> optimal_failure_finding_interval(  # doctest: +ELLIPSIS
    ...     trip, target_unavailability=0.009, test_duration=8.0
    ... )
    Traceback (most recent call last):
        ...
    ValueError: No test interval ... the least is 0.00943379, testing it ...

    A trip demanded once in 5 years, $400 a test and $250,000 a demand it
    does not meet, its tests seeing 9 failures in 10, and all of them:

    >>> trip = NonRepairable(surv.Exponential.from_params([0.05]))
    >>> prices = dict(
    ...     test_cost=400.0, demand_rate=0.2, consequence_cost=250_000.0,
    ...     demands_reveal=True,
    ... )
    >>> result = optimal_failure_finding_interval(
    ...     trip, coverage=0.9, **prices
    ... )
    >>> round(result.interval, 3), round(result.cost_rate)
    (0.644, 2496)
    >>> result = optimal_failure_finding_interval(trip, **prices)
    >>> round(result.interval, 3), round(result.cost_rate)
    (0.594, 1380)

    How sure an interval is, with three failures behind the trip's life
    (and a fourth trip still working at 600,000 hours):

    >>> trip = NonRepairable(
    ...     surv.Exponential.fit(
    ...         [400_000, 700_000, 300_000, 600_000], c=[0, 0, 0, 1]
    ...     )
    ... )
    >>> result = optimal_failure_finding_interval(
    ...     trip, target_unavailability=0.01, uncertainty="fit", seed=1
    ... )
    >>> lower, upper = result.uncertainty["interval"].interval(0.9)
    >>> round(lower), round(result.interval), round(upper)
    (5327, 13423, 34761)
    """
    _check_protective(protective)
    prices = _prices(test_cost, repair_cost, consequence_cost, demand_rate)
    test, _, consequence, demand = prices
    how = _how_tested(
        protective,
        test_duration,
        renewed_at_test,
        coverage,
        demands_reveal,
        demand,
    )
    if target_multiple_failure_rate is not None:
        if target_unavailability is not None:
            raise ValueError(
                "Give a target_unavailability or a "
                "target_multiple_failure_rate, not both: each is the "
                "other given the demand_rate."
            )
        limit = checks.finite(
            target_multiple_failure_rate,
            "target_multiple_failure_rate",
            strict=True,
        )
        if not demand:
            raise ValueError(
                "A target_multiple_failure_rate needs the demand_rate, "
                "more than 0: how often the device is needed."
            )
        if limit >= demand:
            raise ValueError(
                "target_multiple_failure_rate must be less than the "
                f"demand_rate ({demand:g}), which a device always failed "
                f"would give; got {target_multiple_failure_rate!r}."
            )
        target_unavailability = limit / demand
    target = None
    if target_unavailability is not None:
        target = checks.finite(
            target_unavailability, "target_unavailability", strict=True
        )
        if target >= 1.0:
            raise ValueError(
                "target_unavailability is a probability, less than 1; got "
                f"{target_unavailability!r}."
            )
    # With no price on a test, one that takes no time is done all the time.
    elif not (
        (test > 0.0 or how.duration > 0.0) and consequence > 0.0 and demand
    ):
        raise ValueError(
            "Give a target_unavailability or a "
            "target_multiple_failure_rate, or the test_cost, "
            "demand_rate and consequence_cost the cheapest interval is "
            "worked out from."
        )
    try:
        best = _best(protective, target, how, prices)
    except (_NoInterval, _NoTesting) as refusal:
        raise ValueError(str(refusal)) from None
    if uncertainty is None:
        return best
    from repyability.maintenance._uncertainty import with_uncertainty
    from repyability.non_repairable import NonRepairable

    def solve(life) -> FailureFinding:
        part = NonRepairable(life)
        _check_protective(part)
        try:
            return _best(part, target, how, prices)
        except _NoTesting:
            return _finding(part, math.inf, "target", how, prices)

    numbers = (
        "interval",
        "mean_unavailability",
        "mean_time_to_find",
        "failures_found_rate",
        "tests_rate",
        "multiple_failure_rate",
        "cost_rate",
        "test_unavailability",
        "failures_shown_rate",
    )
    return with_uncertainty(
        best,
        [name for name in numbers if getattr(best, name) is not None],
        solve,
        protective.reliability,
        uncertainty,
        label="The device's life",
        n_draws=n_draws,
        seed=seed,
        unanswered=(_NoInterval, NotImplementedError),
    )


# -- on condition ------------------------------------------------------------


@dataclass
class OnCondition(_ResultMapping):
    """Inspecting for a warning of failure: returned by
    [`on_condition`][repyability.on_condition] and
    [`optimal_on_condition_interval`][repyability.optimal_on_condition_interval].

    Attributes
    ----------
    interval : float
        The time between inspections.
    basis : str
        ``"given"``, ``"cost"`` (the cheapest) or ``"target"`` (the
        longest interval that keeps the failures within a limit).
    detection_probability : float
        The chance a warning is found before it becomes a failure.
    failure_rate : float
        Failures (warnings missed) per unit time.
    found_rate : float
        Warnings found, and acted on, per unit time.
    inspection_rate : float
        Inspections per unit time.
    cost_rate : float or None
        Inspections, work on warnings found and failures a unit of time;
        None without prices.
    """

    interval: float
    basis: str
    detection_probability: float
    failure_rate: float
    found_rate: float
    inspection_rate: float
    cost_rate: Optional[float]


def _warning_model(warning):
    """``(sf, mean)`` of the warning time: a number is a fixed warning."""
    if checks.is_number(warning):
        x = checks.finite(warning, "pf_interval", strict=True)
        return (lambda t: np.where(np.asarray(t) < x, 1.0, 0.0)), x, x
    if not hasattr(warning, "sf"):
        raise TypeError(
            "pf_interval must be a time (a fixed warning) or a surpyval "
            f"model of the warning time; got {warning!r}."
        )
    return (
        lambda t: _survival_at(warning, t),
        _mean_life(warning),
        None,
    )


#: The warning model's quantiles an integral of its survival is split
#: at, so that an interval far longer than the warnings keeps them.
_WARNING_KNOTS = np.array(
    [1e-6, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1 - 1e-6]
    + [1 - 1e-9, 1 - 1e-12]
)


#: The most inspection intervals a miss is summed over: past them the
#: warnings a small detection probability misses again and again are
#: refused, not cut short.
_MAX_INTERVALS = 200_000

_EPS = float(np.finfo(float).eps)


def _within_interval(
    knots, func, a: float, tau: float, most: float, noise: float
) -> float:
    """The mean of ``func(u)`` over ``u`` in [0, 1], the point ``a + tau
    u`` of an inspection interval, ``func`` between 0 and ``most``: on
    pieces between ``knots``, the warning's quantiles, so an interval far
    longer than the warnings keeps them, and never multiplied by ``tau``, so
    a tiny one keeps its digits; to the ``noise`` of the values ``func``
    subtracts."""
    from repyability.rbd._mean_lifetime import _integrate

    if not most > 0.0:
        return 0.0
    with np.errstate(over="ignore"):  # a knot far past a tiny interval
        inside = (knots - a) / tau
    inside = inside[(inside > 0.0) & (inside < 1.0)]
    edges = np.unique(np.concatenate(([0.0], inside, [1.0])))
    rtol = max(1e-12, noise / most)
    return _integrate(func, edges, rtol, "the chance of a miss")


def _rounded(chance: float) -> float:
    """A ``chance``, times how many roundings of itself one of its log is."""
    return chance * max(1.0, -math.log(chance)) if chance > 0.0 else 0.0


def _power_of_q(p: float):
    """``k -> (1 - p)^k`` as ``exp(k log1p(-p))``, so a ``p`` too small
    to change ``1 - p`` still counts, and many powers do not gather its
    rounding (0 from ``k = 1`` for ``p = 1``)."""
    if p >= 1.0:
        return lambda k: 1.0 if k == 0 else 0.0
    log_q = math.log1p(-p)
    return lambda k: math.exp(k * log_q)


def _warning_cdf(warning):
    """The warning model's CDF, of times: its own where it has one (the
    digits of a small chance kept), else one less its survival."""
    if callable(getattr(warning, "ff", None)):
        return lambda t: _failed_at(warning, t)
    return lambda t: 1.0 - _survival_at(warning, t)


def _warning_knots(warning) -> np.ndarray:
    """The quantiles that a warning model's integrals are split at, of the
    warnings that ever end; none of a fixed warning."""
    from repyability.rbd._model_utils import never_fails

    if checks.is_number(warning):
        return np.empty(0)
    ends = _WARNING_KNOTS * (1.0 - never_fails(warning))
    knots = np.ravel(np.asarray(warning.qf(ends), dtype=float))
    return knots[np.isfinite(knots)]


def _miss(warning, tau: float, p: float, knots=None) -> float:
    """The chance an inspection every ``tau``, finding a warning with
    probability ``p`` each time, misses it before the failure, worked out
    as itself (not one less the chance it is found, which would round a
    small miss to 0), as a sum of parts none of which is subtracted.
    ``knots`` are the warning's (``_warning_knots``), for one asked of again
    and again."""
    q = 1.0 - p
    power = _power_of_q(p)
    sf, mean, fixed = _warning_model(warning)
    if fixed is not None:
        # q^n (1 - p f), n whole intervals in the warning and f the rest,
        # with 1 - p f = q + p (1 - f) and 1 - f from the exact remainder.
        whole = math.floor(fixed / tau)
        left = ((whole + 1) * tau - fixed) / tau
        return power(whole) * (q + p * left)
    # A warning of length x in [a, a + tau) is missed by its first k
    # inspections with q^k, and by the next with q + p (1 - u), u = (x -
    # a) / tau: over the interval, q^k (q (F(b) - F(a)) + p times the mean
    # over u of F(a + tau u) - F(a)). Where most warnings have ended by b,
    # the same from the survival: R(a) - R(b), and R(a) - R(a + tau u).
    # A warning of length 0 (a model's mass at 0) is always missed.
    from repyability.rbd._model_utils import never_fails

    cdf = _warning_cdf(warning)
    knots = _warning_knots(warning) if knots is None else knots
    never = never_fails(warning)
    own = getattr(warning, "ff", None)
    own = own if callable(own) else None
    miss, k = 1.0 - float(sf(0.0)), 0
    while True:
        a, b = k * tau, (k + 1) * tau
        by = float(cdf(b))
        if by <= 0.5:
            fa = float(cdf(a))
            ended = by - fa
            # One less a survival (a model without its own CDF) is good
            # to a rounding of 1, a CDF to one of its value, or of its log
            # (surpyval takes the powers of a tiny ratio through the log).
            noise = 4 * _EPS * (1.0 if own is None else _rounded(by))
            spread = _within_interval(
                knots, lambda u: cdf(a + tau * u) - fa, a, tau, ended, noise
            )
        else:
            ra = float(sf(a))
            ended = ra - float(sf(b))
            spread = _within_interval(
                knots,
                lambda u: ra - sf(a + tau * u),
                a,
                tau,
                ended,
                4 * _EPS * ra,
            )
        miss += power(k) * (q * ended + p * spread)
        k += 1
        # The terms from interval k on come to at most q^k (R(k tau) -
        # R(inf)): each warning that ends after k tau is missed by its
        # first k inspections, and one that never ends is never missed.
        if power(k) * (float(sf(k * tau)) - never) <= 1e-16 * miss:
            break
        if k >= _MAX_INTERVALS:
            raise NotImplementedError(
                f"Inspecting every {tau:g} with a detection_probability of "
                f"{p:g}, a warning is missed over more than "
                f"{_MAX_INTERVALS:,} inspections, too many to sum: give a "
                "larger detection_probability or a longer interval."
            )
    return miss


def _on_condition(
    warning, tau, basis, p, onset, inspection, found, failed
) -> OnCondition:
    miss = _miss(warning, tau, p)
    detect = 1.0 - miss
    priced = inspection > 0.0 or found > 0.0 or failed > 0.0
    cost = inspection / tau + onset * (detect * found + miss * failed)
    return OnCondition(
        tau,
        basis,
        detect,
        onset * miss,
        onset * detect,
        1.0 / tau,
        cost if priced else None,
    )


def _on_condition_inputs(
    detection_probability,
    onset_rate,
    inspection_cost,
    found_cost,
    failure_cost,
):
    p = checks.finite(detection_probability, "detection_probability")
    if not 0.0 < p <= 1.0:
        raise ValueError(
            "detection_probability is a probability, more than 0 and at "
            f"most 1; got {detection_probability!r}."
        )
    onset = checks.finite(onset_rate, "onset_rate", strict=True)
    return (
        p,
        onset,
        checks.finite(inspection_cost, "inspection_cost"),
        checks.finite(found_cost, "found_cost"),
        checks.finite(failure_cost, "failure_cost"),
    )


@owns_models
def on_condition(
    pf_interval,
    inspection_interval,
    *,
    onset_rate,
    detection_probability=1.0,
    inspection_cost=0.0,
    found_cost=0.0,
    failure_cost=0.0,
) -> OnCondition:
    """The numbers for inspecting every ``inspection_interval`` for a
    warning that precedes a failure.

    In plain terms: a part shows a detectable sign of trouble some time
    (the P-F interval) before it fails. If you inspect every so often,
    what share of warnings do you catch in time, how many failures are
    left, and what does it cost? The inspections' phase against the
    warnings is random. Exact (see the module's notes).

    Parameters
    ----------
    pf_interval : float or surpyval model
        The time from a warning to the failure: a number for a fixed
        warning, or a fitted model of it.
    inspection_interval : float
        The time between inspections, more than 0.
    onset_rate : float
        Warnings per unit time, in the long run (for a part replaced at
        each, one over its mean life).
    detection_probability : float, optional
        The chance an inspection finds a warning that is there, by
        default 1.
    inspection_cost : float, optional
        What an inspection costs; acting on a warning found (replacing
        the part in time); and a failure the warning ended in. By default
        0.
    found_cost : float, optional
        The companion of ``inspection_cost`` above.
    failure_cost : float, optional
        The companion of ``inspection_cost`` above.

    Returns
    -------
    OnCondition

    Raises
    ------
    NotImplementedError
        If a warning model's miss needs more than 200,000 inspection
        intervals to sum (a tiny ``detection_probability`` at a short
        interval). It is found by summing, so the refusal itself can
        take a minute or two: a longer interval or a larger
        ``detection_probability`` avoids it.

    Examples
    --------
    A warning always 30 days before failure, inspected every 20 days, the
    part failing once in 400 days:

    >>> from repyability import on_condition
    >>> result = on_condition(30.0, 20.0, onset_rate=1 / 400)
    >>> result.detection_probability
    1.0
    >>> on_condition(30.0, 60.0, onset_rate=1 / 400).detection_probability
    0.5
    """
    tau = checks.finite(
        inspection_interval, "inspection_interval", strict=True
    )
    inputs = _on_condition_inputs(
        detection_probability,
        onset_rate,
        inspection_cost,
        found_cost,
        failure_cost,
    )
    return _on_condition(pf_interval, tau, "given", *inputs)


@owns_models
def optimal_on_condition_interval(
    pf_interval,
    *,
    onset_rate,
    inspection_cost=None,
    found_cost=None,
    failure_cost=None,
    detection_probability=1.0,
    target_failure_rate=None,
) -> OnCondition:
    """The interval between inspections for a warning: the longest that
    keeps the failures within a limit, or else the cheapest.

    With a ``target_failure_rate`` it is the longest interval whose
    failures (warnings missed, ``onset_rate`` times the chance a warning
    is missed) do not exceed it: a failure mode with safety or
    environmental consequences, which has a tolerable risk rather than a
    cost to trade. The chance of a miss rises with the interval, so the
    interval is the root. Without a target it is the cheapest, which
    needs the prices. Exact.

    Parameters
    ----------
    pf_interval : float or surpyval model
        As for [`on_condition`][repyability.on_condition].
    onset_rate : float
        As for [`on_condition`][repyability.on_condition].
    inspection_cost : float, optional
        The prices, as for [`on_condition`][repyability.on_condition]; for
        the cheapest interval the inspection and the failure must cost
        something, and a failure more than acting on a warning. With a
        target they are optional, and give the cost rate.
    found_cost : float, optional
        The companion of ``inspection_cost`` above.
    failure_cost : float, optional
        The companion of ``inspection_cost`` above.
    detection_probability : float, optional
        As for [`on_condition`][repyability.on_condition].
    target_failure_rate : float, optional
        The most the failures (warnings missed) per unit time may be,
        more than 0 and less than the ``onset_rate``.

    Returns
    -------
    OnCondition
        At the interval chosen, with ``basis`` ``"target"`` or ``"cost"``;
        at the cheapest, ``interval`` is ``inf`` if inspecting never pays.

    Raises
    ------
    ValueError
        If a target is out of range or no interval meets it, or, without
        a target, the prices the cheapest interval needs are not given.

    Examples
    --------
    >>> from repyability import optimal_on_condition_interval
    >>> best = optimal_on_condition_interval(
    ...     30.0, onset_rate=1 / 400, inspection_cost=20.0,
    ...     found_cost=300.0, failure_cost=5000.0,
    ... )
    >>> round(best.interval, 1), round(best.detection_probability, 6)
    (30.0, 1.0)

    A warning of 3 months found 9 times in 10, a warning every 5 years,
    and at most one failure in 1,000 years:

    >>> limit = optimal_on_condition_interval(
    ...     0.25, onset_rate=0.2, detection_probability=0.9,
    ...     target_failure_rate=1e-3,
    ... )
    >>> round(limit.interval, 6), round(limit.failure_rate, 9), limit.basis
    (0.097826, 0.001, 'target')
    """
    if target_failure_rate is not None:
        return _on_condition_for_target(
            pf_interval,
            onset_rate,
            detection_probability,
            target_failure_rate,
            inspection_cost,
            found_cost,
            failure_cost,
        )
    if inspection_cost is None or found_cost is None or failure_cost is None:
        raise ValueError(
            "The cheapest interval needs an inspection_cost, a found_cost "
            "and a failure_cost; or give a target_failure_rate."
        )
    inputs = _on_condition_inputs(
        detection_probability,
        onset_rate,
        inspection_cost,
        found_cost,
        failure_cost,
    )
    p, onset, inspection, found, failed = inputs
    if not (inspection > 0.0 and failed > found):
        raise ValueError(
            "The cheapest interval needs an inspection_cost, and a "
            "failure_cost above the found_cost."
        )
    _, mean, fixed = _warning_model(pf_interval)
    scale, knots = mean, _warning_knots(pf_interval)

    def rate(log_tau: float) -> float:
        tau = math.exp(log_tau)
        miss = _miss(pf_interval, tau, p, knots)
        return inspection / tau + onset * (
            (1.0 - miss) * found + miss * failed
        )

    grid = np.linspace(math.log(1e-3 * scale), math.log(30.0 * scale), 240)
    # From the longest, to where the inspections alone cost more than the
    # best so far: so does any shorter one.
    values = np.full(grid.size, math.inf)
    for i in reversed(range(grid.size)):
        if inspection / math.exp(grid[i]) > values.min():
            break
        values[i] = rate(grid[i])
    i = int(np.argmin(values))
    if i == len(grid) - 1:
        return OnCondition(
            math.inf, "cost", 0.0, onset, 0.0, 0.0, onset * failed
        )
    low, high = grid[max(i - 1, 0)], grid[i + 1]
    refined = minimize_scalar(
        rate, bounds=(low, high), method="bounded", options={"xatol": 1e-12}
    )
    best = refined.x if refined.fun <= values[i] else grid[i]
    # A fixed warning makes the rate piecewise smooth, with its best at
    # the edge of a step: also try the warning's length and its fractions.
    if fixed is not None:
        candidates = [fixed / n for n in range(1, 21)]
        best = math.log(
            min(
                candidates + [math.exp(best)],
                key=lambda tau: rate(math.log(tau)),
            )
        )
    return _on_condition(pf_interval, math.exp(best), "cost", *inputs)


def _on_condition_for_target(
    pf_interval,
    onset_rate,
    detection_probability,
    target_failure_rate,
    inspection_cost,
    found_cost,
    failure_cost,
) -> OnCondition:
    """The longest interval whose missed warnings come at no more than
    the target: the chance of a miss rises with the interval (for a fixed
    warning ``x``, ``q^floor(k) (1 - p frac(k))`` at ``k = x / tau`` is
    continuous and falls as ``k`` grows; a spread warning mixes such
    terms), so it is the root."""
    inputs = _on_condition_inputs(
        detection_probability,
        onset_rate,
        0.0 if inspection_cost is None else inspection_cost,
        0.0 if found_cost is None else found_cost,
        0.0 if failure_cost is None else failure_cost,
    )
    p, onset = inputs[0], inputs[1]
    limit = checks.finite(
        target_failure_rate, "target_failure_rate", strict=True
    )
    if limit >= onset:
        raise ValueError(
            f"The failures come at most at the onset_rate ({onset:g}), "
            f"within the limit of {limit:g} with no inspection: none is "
            "needed for it."
        )
    sf, mean, fixed = _warning_model(pf_interval)
    # Warnings of length 0 are missed at any interval; any other is found
    # once the interval is short enough.
    floor = onset * (1.0 - float(sf(0.0)))
    if floor >= limit:
        raise ValueError(
            f"No inspection interval keeps the failures within {limit:g}: "
            f"warnings too short to be found leave them at {floor:g}."
        )

    knots = _warning_knots(pf_interval)

    def missed(tau: float) -> float:
        return onset * _miss(pf_interval, tau, p, knots)

    def within(tau: float) -> bool:
        return missed(tau) <= limit

    # From the warning's mean, out to an interval within the limit and one
    # past it, by factors that square (2, 4, 16, ...), so a limit hundreds
    # of decades away is reached in a few steps; then halved.
    if not math.isfinite(mean):  # some warnings never end: their median
        mean = float(np.ravel(pf_interval.qf(0.5))[0])
    low = high = mean
    factor = 2.0
    if within(mean):
        while within(high):
            low, high = high, min(high * factor, 1e300)
            factor = factor * factor
    else:
        while not within(low):
            if low == np.finfo(float).tiny:
                raise NotImplementedError(
                    "The interval within the limit is shorter than a "
                    "number can hold: give a larger target_failure_rate."
                )
            low, high = max(low / factor, np.finfo(float).tiny), low
            factor = factor * factor
    tau = last_within(within, low, high)
    # A spread warning is missed with some chance at any interval: a miss
    # of 0 there has gone below what a number holds, and so has the limit.
    if fixed is None and missed(tau) == 0.0:
        raise NotImplementedError(
            f"The limit of {limit:g} is below the smallest chance of a "
            "miss a number can hold for this warning: give a larger "
            "target_failure_rate."
        )
    return _on_condition(pf_interval, tau, "target", *inputs)
