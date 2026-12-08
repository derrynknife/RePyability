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
cycle from new ends at the test that finds the failure, the ``j``-th with
probability ``R((j - 1) tau) - R(j tau)``, so the mean cycle is ``tau
sum_{j>=0} R(j tau)``, and the mean unavailability (the average chance
the device is failed when a demand comes) is::

    U = 1 - MTTF / (tau sum_{j>=0} R(j tau)),

which for an exponential life is ``1 - (1 - exp(-lambda tau)) / (lambda
tau)``, close to ``lambda tau / 2``. Demands come at a rate ``d``, so the
multiple failures (a demand met by a failed device) come at ``d U``.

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
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, minimize_scalar

from repyability.rbd.results import _ResultMapping
from repyability.utils import checks

#: Terms of a failure-finding sum, and the share of the unavailability
#: by which what is left of the sum may be off when it ends.
_MAX_TESTS = 20_000_000
_TAIL = 1e-10


def _number(value, name: str, low: float = 0.0, strict: bool = False) -> float:
    ok = (
        checks.is_number(value)
        and math.isfinite(float(value))
        and (float(value) > low if strict else float(value) >= low)
    )
    if not ok:
        bound = "more than" if strict else "at least"
        raise ValueError(
            f"{name} must be a number, {bound} {low:g}; got {value!r}."
        )
    return float(value)


def _survival_at(model, times) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    return np.asarray(model.sf(times), dtype=float).reshape(times.shape)


def _mean_life(model) -> float:
    from repyability.rbd._model_utils import model_mean

    return model_mean(model)


def _replacement_time(part) -> float:
    ttr = getattr(part, "time_to_replace", None)
    if ttr is None or isinstance(ttr, str):
        return 0.0
    from repyability.rbd._model_utils import model_mean

    return model_mean(ttr)


def _life_integral(part, until: float) -> float:
    """``M(until)``: the integral of the survival function to ``until``."""
    from repyability.rbd._mean_lifetime import _integrate, model_knots

    knots = model_knots(part.reliability)
    inside = knots[(knots > 0.0) & (knots < until)]
    return float(
        _integrate(
            lambda x: _survival_at(part.reliability, x).ravel(),
            np.concatenate(([0.0], inside, [until])),
        )
    )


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
        The long-run share of time the part is working.
    cost_rate : float or None
        The long-run cost a unit of time (the unplanned cost times the
        failure rate); None without an unplanned cost.
    """

    mean_life: float
    mean_replacement_time: float
    failure_rate: float
    availability: float
    cost_rate: Optional[float]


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
    mean = _mean_life(part.reliability)
    ttr = _replacement_time(part)
    cycle = mean + ttr
    cost = getattr(part, "cu", None)
    return RunToFailure(
        mean,
        ttr,
        1.0 / cycle,
        mean / cycle,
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
    interval = _number(interval, "interval", strict=True)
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
    return float(np.ravel(model.ff(np.array([age])))[0])


def _age_for_probability(part, probability) -> float:
    """``T = F^-1(p)``: ``F`` rises with the age, so its quantile is the
    longest age within ``p``."""
    from repyability.rbd._model_utils import never_fails

    p = _number(probability, "target_failure_probability", strict=True)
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
    age = float(np.ravel(model.qf(p))[0])
    # The quantile to its last bits may land past the limit (by tens of
    # ulps): step back, by steps that double, to an age within it.
    step = np.spacing(age)
    while _failed_by(model, age) > p and age > 0.0:
        age, step = max(age - step, 0.0), 2.0 * step
    return age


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

    r = _number(rate, "target_failure_rate", strict=True)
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
            "that could meet the limit cannot be found from it."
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
    # Halve the bracket, the low end within the limit, the high above.
    while high - low > 4.0 * np.spacing(high):
        middle = 0.5 * (low + high)
        if excess(middle) <= 0.0:
            low = middle
        else:
            high = middle
    return float(low)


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
        The time between tests.
    basis : str
        ``"given"``, ``"target"`` (the longest interval meeting the
        target) or ``"cost"`` (the cheapest).
    mean_unavailability : float
        The average chance the device is failed when it is needed.
    mean_time_to_find : float
        The mean time a failure stays hidden before a test finds it.
    failures_found_rate : float
        Failures found per unit time.
    tests_rate : float
        Tests per unit time.
    multiple_failure_rate : float or None
        Demands met by a failed device per unit time (the demand rate
        times the mean unavailability); None without a demand rate.
    cost_rate : float or None
        Tests, repairs and the consequence of multiple failures a unit of
        time; None without prices.
    """

    interval: float
    basis: str
    mean_unavailability: float
    mean_time_to_find: float
    failures_found_rate: float
    tests_rate: float
    multiple_failure_rate: Optional[float]
    cost_rate: Optional[float]


def _unavailability(part, tau: float) -> tuple:
    """``(U, mean cycle)`` of a device tested every ``tau``: see the
    module's notes."""
    from repyability.rbd._common import _constant_rate

    mean = _mean_life(part.reliability)
    rate = _constant_rate(part.reliability)
    if rate is not None:
        x = rate * tau
        decay = -math.expm1(-x)
        return _exponential_unavailability(x), tau / decay
    chunk, total, j = 4096, 0.0, 0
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
    rest = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        with warnings.catch_warnings():
            # The last piece, to infinity, past the time by which all but
            # 1e-300 of lives end, is far below what is asked of it,
            # whatever quad says of its last digits.
            if not np.isfinite(hi) and float(_survival_at(life, lo)) <= 1e-300:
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
    if part.model_parameterization not in ("parametric", "degradation"):
        raise NotImplementedError(
            "failure finding needs a life with a survival function in "
            "closed form (a surpyval parametric distribution or mixture); "
            f"this part's is {part.model_parameterization}."
        )


def _prices(test_cost, repair_cost, consequence_cost, demand_rate):
    test = _number(test_cost, "test_cost")
    repair = _number(repair_cost, "repair_cost")
    consequence = _number(consequence_cost, "consequence_cost")
    demand = (
        None if demand_rate is None else _number(demand_rate, "demand_rate")
    )
    if consequence > 0.0 and demand is None:
        raise ValueError(
            "A consequence_cost needs the demand_rate: how often the "
            "device is needed."
        )
    return test, repair, consequence, demand


def _finding(part, tau, basis, test, repair, consequence, demand):
    unavailability, cycle = _unavailability(part, tau)
    mean = _mean_life(part.reliability)
    found = 1.0 / cycle
    multiple = None if demand is None else demand * unavailability
    cost = test / tau + repair * found
    if multiple is not None:
        cost += consequence * multiple
    priced = test > 0.0 or repair > 0.0 or consequence > 0.0
    return FailureFinding(
        tau,
        basis,
        unavailability,
        cycle - mean,
        found,
        1.0 / tau,
        multiple,
        cost if priced else None,
    )


def failure_finding(
    protective,
    test_interval,
    *,
    test_cost=0.0,
    repair_cost=0.0,
    demand_rate=None,
    consequence_cost=0.0,
) -> FailureFinding:
    """The numbers for testing a hidden failure every ``test_interval``:
    how often the device is found failed when it is needed, and what the
    testing costs.

    In plain terms: a protective device (a relief valve, a trip) fails
    without anyone knowing, and the failure shows only when it is tested.
    If the protected event comes at random, how likely is it to find the
    device failed, how often does that happen, and what does it cost to
    test? A test finds and repairs a failed device as new; one that has
    not failed carries on at its age. Tests take no time. Exact (see the
    module's notes).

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

    Returns
    -------
    FailureFinding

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
    """
    _check_protective(protective)
    tau = _number(test_interval, "test_interval", strict=True)
    prices = _prices(test_cost, repair_cost, consequence_cost, demand_rate)
    return _finding(protective, tau, "given", *prices)


def optimal_failure_finding_interval(
    protective,
    *,
    target_unavailability=None,
    target_multiple_failure_rate=None,
    test_cost=0.0,
    repair_cost=0.0,
    demand_rate=None,
    consequence_cost=0.0,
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

    Returns
    -------
    FailureFinding
        At the interval chosen, with ``basis`` ``"target"`` or ``"cost"``.

    Raises
    ------
    ValueError
        If neither a target nor all the prices a cost needs are given,
        both targets are given, a target is out of range, or a
        ``target_multiple_failure_rate`` comes without a ``demand_rate``.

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
    """
    _check_protective(protective)
    prices = _prices(test_cost, repair_cost, consequence_cost, demand_rate)
    test, _, consequence, demand = prices
    scale = _mean_life(protective.reliability)
    if target_multiple_failure_rate is not None:
        if target_unavailability is not None:
            raise ValueError(
                "Give a target_unavailability or a "
                "target_multiple_failure_rate, not both: each is the "
                "other given the demand_rate."
            )
        limit = _number(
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
    if target_unavailability is not None:
        target = _number(
            target_unavailability, "target_unavailability", strict=True
        )
        if target >= 1.0:
            raise ValueError(
                "target_unavailability is a probability, less than 1; got "
                f"{target_unavailability!r}."
            )

        def excess(log_tau: float) -> float:
            return _unavailability(protective, math.exp(log_tau))[0] - target

        most = math.log(50.0 * scale)
        if excess(most) <= 0.0:
            raise ValueError(
                "The device stays within the target at any test interval "
                "up to 50 mean lives: it needs no testing for it."
            )
        # From an estimate, out to a bracket: halving or doubling. A
        # device carries its age through the tests, so in the long run a
        # failure waits half an interval a mean life: U is near tau / (2
        # MTTF) for a short interval, whatever the life.
        low = high = min(math.log(2.0 * target * scale), most)
        if excess(low) <= 0.0:
            while excess(high) <= 0.0:
                low, high = high, min(high + math.log(2.0), most)
        else:
            while excess(low) > 0.0:
                low, high = low - math.log(2.0), low
        tau = math.exp(brentq(excess, low, high, xtol=1e-13))
        # The root to rounding may be a hair past the target: step back,
        # in the interval itself, by steps that double.
        step = np.spacing(tau)
        while _unavailability(protective, tau)[0] > target:
            tau, step = float(tau - step), 2.0 * step
        return _finding(protective, tau, "target", *prices)
    if not (test > 0.0 and consequence > 0.0 and demand):
        raise ValueError(
            "Give a target_unavailability or a "
            "target_multiple_failure_rate, or the test_cost, "
            "demand_rate and consequence_cost the cheapest interval is "
            "worked out from."
        )

    def rate(log_tau: float) -> float:
        return _finding(
            protective, math.exp(log_tau), "cost", *prices
        ).cost_rate  # type: ignore[return-value]

    grid = np.linspace(math.log(1e-4 * scale), math.log(20.0 * scale), 200)
    values = np.array([rate(g) for g in grid])
    i = int(np.argmin(values))
    low, high = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    refined = minimize_scalar(
        rate, bounds=(low, high), method="bounded", options={"xatol": 1e-12}
    )
    best = refined.x if refined.fun <= values[i] else grid[i]
    return _finding(protective, math.exp(best), "cost", *prices)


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
        x = _number(warning, "pf_interval", strict=True)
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
#: How close a sum stopped at the cap must be shown to be, past which it
#: is refused.
_CAP_RTOL = 1e-10

_EPS = float(np.finfo(float).eps)


def _within_interval(
    warning, func, a: float, tau: float, most: float, noise: float
) -> float:
    """The mean of ``func(u)`` over ``u`` in [0, 1], the point ``a + tau
    u`` of an inspection interval, ``func`` between 0 and ``most``: on
    pieces between the warning's quantiles, so an interval far longer
    than the warnings keeps them, and never multiplied by ``tau``, so a
    tiny one keeps its digits; each to 1e-14 of ``most``, which near
    ``u = 0`` (``func`` near 0) a relative tolerance alone cannot meet,
    and to the ``noise`` of the values ``func`` subtracts."""
    if not most > 0.0:
        return 0.0
    knots = np.ravel(np.asarray(warning.qf(_WARNING_KNOTS), dtype=float))
    with np.errstate(over="ignore"):  # a knot far past a tiny interval
        inside = (knots[np.isfinite(knots)] - a) / tau
    inside = inside[(inside > 0.0) & (inside < 1.0)]
    edges = np.unique(np.concatenate(([0.0], inside, [1.0])))
    allowed = (1e-14 * most + noise) / (len(edges) - 1)
    return sum(
        quad(func, lo, hi, epsabs=allowed, epsrel=1e-12, limit=200)[0]
        for lo, hi in zip(edges[:-1], edges[1:])
    )


def _power_of_q(p: float):
    """``k -> (1 - p)^k`` as ``exp(k log1p(-p))``, so a ``p`` too small
    to change ``1 - p`` still counts, and many powers do not gather its
    rounding (0 from ``k = 1`` for ``p = 1``)."""
    if p >= 1.0:
        return lambda k: 1.0 if k == 0 else 0.0
    log_q = math.log1p(-p)
    return lambda k: math.exp(k * log_q)


def _warning_cdf(warning):
    """The warning model's CDF: its own where it has one (the digits of a
    small chance kept), else one less its survival."""
    own = getattr(warning, "ff", None)
    if callable(own):
        return lambda t: float(np.ravel(own(np.array([t])))[0])
    return lambda t: 1.0 - float(np.ravel(warning.sf(np.array([t])))[0])


def _miss(warning, tau: float, p: float) -> float:
    """The chance an inspection every ``tau``, finding a warning with
    probability ``p`` each time, misses it before the failure, worked out
    as itself (not one less the chance it is found, which would round a
    small miss to 0), as a sum of parts none of which is subtracted."""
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
    cdf = _warning_cdf(warning)
    own = getattr(warning, "ff", None)
    own = own if callable(own) else None
    miss, k = 1.0 - float(sf(0.0)), 0
    while True:
        a, b = k * tau, (k + 1) * tau
        if cdf(b) <= 0.5:
            fa = cdf(a)
            ended = cdf(b) - fa
            # One less a survival (a model without its own CDF) is good
            # to a rounding of 1, a CDF to a rounding of its value.
            noise = 4 * _EPS * (1.0 if own is None else cdf(b))
            spread = _within_interval(
                warning, lambda u: cdf(a + tau * u) - fa, a, tau, ended, noise
            )
        else:
            ra = float(sf(a))
            ended = ra - float(sf(b))
            spread = _within_interval(
                warning,
                lambda u: ra - float(sf(a + tau * u)),
                a,
                tau,
                ended,
                4 * _EPS * ra,
            )
        miss += power(k) * (q * ended + p * spread)
        k += 1
        if _miss_is_summed(sf, cdf, tau, p, k, miss):
            break
        if k >= _MAX_INTERVALS:
            # The rest comes to at most q^k R(k tau): close enough to keep,
            # else the sum is refused rather than cut short.
            if power(k) * float(sf(k * tau)) <= _CAP_RTOL * miss:
                break
            raise NotImplementedError(
                f"Inspecting every {tau:g} with a detection_probability of "
                f"{p:g}, a warning is missed over more than "
                f"{_MAX_INTERVALS:,} inspections, too many to sum to "
                f"{_CAP_RTOL:g} of itself: give a "
                "larger detection_probability or a longer interval."
            )
    return miss


def _miss_is_summed(sf, cdf, tau, p, k, miss) -> bool:
    """Whether the terms from interval ``k`` on are a rounding of
    ``miss``: each is at most ``q^k'`` the warnings that end in it, so
    those before interval ``m`` come to at most ``q^k (F(m tau) - F(k
    tau))`` and the rest to ``q^m R(m tau)``, ``m`` taken where ``q^m``
    alone is a rounding of the miss."""
    if p >= 1.0:
        return True
    power = _power_of_q(p)
    least = max(miss, np.finfo(float).tiny)
    allowed = 1e-16 * least
    # q^m at most half of it, worked out in logs (it may be subnormal).
    m = (math.log(0.5e-16) + math.log(least)) / math.log1p(-p)
    # A p so small that 1 - p^m never falls that far: bound by R(k tau).
    m = max(k, math.ceil(m)) if m < 2.0**62 else k
    start = cdf(k * tau)
    if start <= 0.5:
        between = cdf(m * tau) - start
    else:
        between = float(sf(k * tau)) - float(sf(m * tau))
    bound = power(k) * between + power(m) * float(sf(m * tau))
    return bound <= allowed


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
    p = _number(detection_probability, "detection_probability")
    if not 0.0 < p <= 1.0:
        raise ValueError(
            "detection_probability is a probability, more than 0 and at "
            f"most 1; got {detection_probability!r}."
        )
    onset = _number(onset_rate, "onset_rate", strict=True)
    return (
        p,
        onset,
        _number(inspection_cost, "inspection_cost"),
        _number(found_cost, "found_cost"),
        _number(failure_cost, "failure_cost"),
    )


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
        intervals to sum and what is left past them could be more than
        1e-10 of it (a tiny ``detection_probability`` at a short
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
    tau = _number(inspection_interval, "inspection_interval", strict=True)
    inputs = _on_condition_inputs(
        detection_probability,
        onset_rate,
        inspection_cost,
        found_cost,
        failure_cost,
    )
    return _on_condition(pf_interval, tau, "given", *inputs)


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
    _, onset, inspection, found, failed = inputs
    if not (inspection > 0.0 and failed > found):
        raise ValueError(
            "The cheapest interval needs an inspection_cost, and a "
            "failure_cost above the found_cost."
        )
    _, mean, fixed = _warning_model(pf_interval)
    scale = mean

    def rate(log_tau: float) -> float:
        return _on_condition(
            pf_interval, math.exp(log_tau), "cost", *inputs
        ).cost_rate  # type: ignore[return-value]

    grid = np.linspace(math.log(1e-3 * scale), math.log(30.0 * scale), 240)
    values = np.array([rate(g) for g in grid])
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
    limit = _number(target_failure_rate, "target_failure_rate", strict=True)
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

    def missed(tau: float) -> float:
        return onset * _miss(pf_interval, tau, p)

    def within(tau: float) -> bool:
        return missed(tau) <= limit

    # From the warning's mean, out to an interval within the limit and one
    # past it, by factors that square (2, 4, 16, ...), so a limit hundreds
    # of decades away is reached in a few steps; then the root.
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
    # The root in the log of the interval: its ends checked as brentq
    # takes them (exp(log(x)) may be an ulp from x), the low end within
    # the limit and the high past it.
    log_low, log_high = math.log(low), math.log(high)
    while not within(math.exp(log_low)):
        log_low = math.nextafter(log_low, -math.inf)
    while within(math.exp(log_high)):
        log_high = math.nextafter(log_high, math.inf)
    tau = math.exp(
        brentq(
            lambda g: missed(math.exp(g)) - limit,
            log_low,
            log_high,
            xtol=1e-14,
        )
    )
    # The root to rounding may be a hair past the limit: step back, by
    # steps that double, to an interval within it.
    step = np.spacing(tau)
    while not within(tau):
        tau, step = max(math.exp(log_low), tau - step), 2.0 * step
    # A spread warning is missed with some chance at any interval: a miss
    # of 0 there has gone below what a number holds, and so has the limit.
    if fixed is None and missed(tau) == 0.0:
        raise NotImplementedError(
            f"The limit of {limit:g} is below the smallest chance of a "
            "miss a number can hold for this warning: give a larger "
            "target_failure_rate."
        )
    return _on_condition(pf_interval, tau, "target", *inputs)
