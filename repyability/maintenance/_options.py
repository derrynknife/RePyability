"""Choices about one part's replacement, compared as costs from the part's
state now (UC-6 and UC-11 of this package's ``README.md``, and the
small calculators for a visit schedule).

Everything is in model time: the part's age now, and the times from now
to the next planned replacement, to a shut or to a visit. Dates, calendars
and the work orders behind them are for the caller to turn into these.

**Comparing options** (``compare_replacement_options``). A plan replaces
the part on fixed times, the next ``due_in`` from now and the following
one ``every`` later (block replacement); a failure is replaced at once at
the unplanned cost. The options differ in when the planned replacement is
done, or whether: each is costed to the following planned replacement, at
``horizon = due_in + every``, where every option has a new part in. A
replacement at time ``u`` for price ``p`` costs, in present value at the
discount rate ``r``::

    F_age(u) + exp(-r u) (p + F_0(horizon - u))

with ``F_a(t)`` the expected discounted cost of the failures in ``t`` of a
part ``a`` old, each replaced by a new one at once (exact: a
[`RepairableRBD`][repyability.RepairableRBD] component's ``expected_cost``).
Skipping it costs ``F_age(horizon)``. The replacement at the horizon is the
same in every option and left out. The planned replacement is made whether
or not the part failed since: a plan on fixed times, as for
[`skip_next_replacement`][repyability.NonRepairable.skip_next_replacement],
whose answer this agrees with.

**A delay** (``delay_effect``). A replacement planned ``planned_in`` from
now is done ``done_in`` from now instead. Taken as one cycle to the
replacement, the part survives to ``u`` with ``S(u) = R(age + u) / R(age)``
and the replacement costs::

    cost(u) = planned exp(-r u) S(u) + unplanned (1 - exp(-r u) S(u) - r M(u)),
    M(u) = integral of exp(-r x) S(x) from 0 to u.

The delay adds ``cost(done_in) - cost(planned_in)`` and
``S(planned_in) - S(done_in)`` to the chance the part fails first.

**A tolerance** (``slack_effect``). A task due at age ``T`` that may be
done up to ``slack`` late: the age replacement's chance of a failure first
and its long-run cost rate, at ``T`` and at ``T + slack``; and the cost
rate with every replacement late by a time of its own, any up to ``slack``
as likely: a cycle's mean cost over its mean length.

**A part renewed at each service** (``renewal_forecast``). From the part's
age and how far it is into the service interval, the chance it fails
before each service, and the expected failures, renewals and cost over a
window: a one-component [`RepairableRBD`][repyability.RepairableRBD]
(exact), against the part's best age replacement.
"""

import math
from dataclasses import dataclass
from typing import List, Mapping, Optional

import numpy as np

from repyability.rbd._model_utils import reached
from repyability.rbd.results import _ResultMapping
from repyability.utils import checks


def _number(value, name: str, low: float = 0.0, strict: bool = False):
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


def _require_closed_form(part, what: str) -> None:
    part._require_costs()
    require_life(part, f"{what} needs")


def require_life(part, needs: str) -> None:
    """Refuse a part whose life has no survival function in closed form,
    for what ``needs`` one (its name and its verb)."""
    if part.model_parameterization not in ("parametric", "degradation"):
        raise NotImplementedError(
            f"{needs} a life with a survival function in closed form "
            "(a surpyval parametric distribution, mixture or degradation "
            f"process); this part's is {part.model_parameterization}. "
            + _instead(part)
        )


def _instead(part) -> str:
    """What to do with a part whose life has no survival function in closed
    form."""
    if part.model_parameterization == "non-parametric":
        return (
            "Fit a distribution to the same data in surpyval "
            "(surpyval.Weibull.fit, say) and give that."
        )
    if getattr(part.reliability, "is_simulated", False):
        return (
            "Only simulations take this life: give it to a component of a "
            "RepairableRBD, with the plan as its 'preventive', and ask "
            "availability() or cost()."
        )
    return (
        "Give the part a NonRepairableRBD with this life as its one node, "
        "which is worked out as a distribution is."
    )


def _survival(part, age: float):
    """``S(u)``, the chance that a unit ``age`` old and working is still
    working ``u`` later, ``R(age + u) / R(age)``, as a function of arrays
    of times; a new one's is ``R(u)``, as it may be dead on arrival."""
    from repyability.non_repairable import _from

    sf = part.reliability_function
    if not reached(sf(age)):
        raise ValueError(
            f"The life gives no chance of a unit working at age {age:g}."
        )
    surviving, _ = _from(part, age)

    def lasting(u):
        u = np.asarray(u, dtype=float)
        return np.asarray(sf(age + u), dtype=float).reshape(u.shape) / (
            surviving
        )

    return lasting


def _discounted_length(part, age: float, until: float, rate: float) -> float:
    """``M(until)``: the integral of ``exp(-r x) S(x)`` to ``until``
    (``inf``: over the whole life, endless where its mean is and nothing
    is discounted)."""
    from repyability.rbd._mean_lifetime import (
        _integrate,
        mean_lifetime,
        model_kinks,
        model_knots,
    )

    survival = _survival(part, age)

    def discounted(x: np.ndarray) -> np.ndarray:
        return np.exp(-rate * x) * np.ravel(survival(x))

    if until <= 0.0:
        return 0.0
    knots = model_knots(part.reliability) - age
    if math.isinf(until):
        return float(
            mean_lifetime(
                discounted, knots, model_kinks(part.reliability) - age
            )
        )
    inside = knots[(knots > 0.0) & (knots < until)]
    return float(
        _integrate(discounted, np.concatenate(([0.0], inside, [until])))
    )


def _single_cycle_cost(part, age: float, until: float, rate: float) -> float:
    """The present value of one cycle: a planned replacement at ``until``
    (at its planned cost) unless the part fails first (at its unplanned
    cost)."""
    kept, failed, _ = _cycle(part, until, rate, age)
    return part.cu * failed + part.cp * kept


def _unit(part, plan: Optional[dict] = None):
    """A one-component diagram of the part, replaced in no time."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    spec: dict = {
        "reliability": part.reliability,
        "repairability": "instant",
        "replace_cost": part.cu,
    }
    if plan is not None:
        spec["preventive"] = plan
    return RepairableRBD([("s", "unit"), ("unit", "t")], {"unit": spec})


def _failure_costs(part, age: float, times, rate: float) -> np.ndarray:
    """``F_age(t)``: the expected discounted cost of the failures in each
    ``t`` of a part ``age`` old, each replaced by a new one at once."""
    from repyability.rbd.node_state import NodeState

    times = np.asarray(times, dtype=float)
    out = np.zeros(times.shape)
    positive = times > 0.0
    if positive.any():
        state = {"unit": NodeState(age=age)}
        out[positive] = np.asarray(
            _unit(part)
            .expected_cost(times[positive], state=state, discount_rate=rate)
            .mean,
            dtype=float,
        ).ravel()
    return out


# -- comparing options (UC-6) ------------------------------------------------


@dataclass
class OptionValue(_ResultMapping):
    """One option of
    [`ReplacementComparison`][repyability.ReplacementComparison].

    Attributes
    ----------
    kind : str
        ``"replace"`` (as planned), ``"now"``, ``"defer"``, ``"shut"`` (move
        to a shut) or ``"skip"``.
    name : str
        The option's name: its kind, or the shut's name.
    time : float or None
        When the planned replacement is done, from now; None for skipping.
    price : float or None
        What the planned replacement costs; None for skipping.
    cost : float
        The present-value cost to the following planned replacement.
    saving : float
        What it saves against replacing as planned: that cost less this
        one (positive: cheaper than the plan).
    """

    kind: str
    name: str
    time: Optional[float]
    price: Optional[float]
    cost: float
    saving: float


@dataclass
class ReplacementComparison(_ResultMapping):
    """The options for a part's next planned replacement, compared as
    present-value costs from its age now: returned by
    [`NonRepairable.compare_replacement_options`][repyability.NonRepairable.compare_replacement_options].

    Attributes
    ----------
    age : float
        The part's age now.
    due_in : float
        The time from now to its next planned replacement.
    every : float
        The plan's interval: the following planned replacement is this
        long after the next.
    horizon : float
        ``due_in + every``, to which every option is costed.
    discount_rate : float
        The continuous discount rate.
    options : list of OptionValue
        Every option, replacing as planned first.
    best : OptionValue
        The cheapest option (on a tie, the earlier).
    """

    age: float
    due_in: float
    every: float
    horizon: float
    discount_rate: float
    options: List[OptionValue]
    best: OptionValue


def _shuts(shuts) -> list:
    if shuts is None:
        return []
    items = shuts.items() if isinstance(shuts, Mapping) else shuts
    out = []
    for i, item in enumerate(items):
        if (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
        ):
            name, (time, price) = item[0], item[1]
        else:
            name, (time, price) = f"shut {i + 1}", item
        out.append((name, time, price))
    return out


def compare_replacement_options(
    part,
    age,
    due_in,
    every,
    *,
    defer_by=(),
    shuts=None,
    discount_rate=0.0,
) -> ReplacementComparison:
    """The work of ``NonRepairable.compare_replacement_options``."""
    _require_closed_form(part, "compare_replacement_options")
    age = _number(age, "age")
    every = _number(every, "every", strict=True)
    due_in = _number(due_in, "due_in", strict=True)
    if due_in > every:
        raise ValueError(
            f"due_in ({due_in:g}) must be at most every ({every:g}): the "
            "next planned replacement is within one interval."
        )
    rate = _number(discount_rate, "discount_rate")
    horizon = due_in + every
    from repyability.maintenance._skip import _warn_discounted_away

    _warn_discounted_away(part, rate, [horizon])
    plans = [("replace", "replace", due_in, part.cp)]
    if due_in > 0.0:
        plans.append(("now", "now", 0.0, part.cp))
    for delay in np.atleast_1d(checks.real_array(defer_by, "defer_by")):
        if not (0.0 < delay and due_in + delay <= horizon):
            raise ValueError(
                "Each defer_by must be more than 0 and at most every "
                f"({every:g}), so that the replacement is done before the "
                f"following one; got {delay!r}."
            )
        plans.append(
            ("defer", f"defer by {delay:g}", due_in + float(delay), part.cp)
        )
    for name, time, price in _shuts(shuts):
        time = _number(time, f"The time of {name!r}")
        price = _number(price, f"The price of {name!r}")
        if time > horizon:
            raise ValueError(
                f"{name!r} is at {time:g}, past the following planned "
                f"replacement ({horizon:g}): move it before it."
            )
        plans.append(("shut", name, time, price))
    times = np.array([p[2] for p in plans])
    own = _failure_costs(part, age, np.append(times, horizon), rate)
    fresh = _failure_costs(part, 0.0, horizon - times, rate)
    costs = [
        own[i] + math.exp(-rate * t) * (p[3] + fresh[i])
        for i, (p, t) in enumerate(zip(plans, times))
    ]
    planned_cost = costs[0]
    options = [
        OptionValue(kind, name, time, price, cost, planned_cost - cost)
        for (kind, name, time, price), cost in zip(plans, costs)
    ]
    skip = float(own[-1])
    options.append(
        OptionValue("skip", "skip", None, None, skip, planned_cost - skip)
    )
    best = min(options, key=lambda option: option.cost)
    return ReplacementComparison(
        age, due_in, every, horizon, rate, options, best
    )


# -- a delay, and a tolerance ------------------------------------------------


@dataclass
class DelayEffect(_ResultMapping):
    """What delaying a planned replacement adds: returned by
    [`NonRepairable.delay_effect`][repyability.NonRepairable.delay_effect],
    [`cost_of_waiting_for_visit`][repyability.NonRepairable.cost_of_waiting_for_visit]
    and
    [`cost_of_missed_visit`][repyability.NonRepairable.cost_of_missed_visit].

    Attributes
    ----------
    age : float
        The part's age now.
    planned_in : float
        When the replacement was planned and when it is done, from now.
    done_in : float
        The companion of ``planned_in`` above.
    delay : float
        ``done_in - planned_in``.
    failure_probability_planned : float
        The chance the part fails before the replacement, planned and
        delayed.
    failure_probability_done : float
        The companion of ``failure_probability_planned`` above.
    added_failure_probability : float
        Their difference: the risk the delay adds.
    cost_planned : float
        The present-value cost of the cycle to the replacement (the part's
        planned cost if it survives, its unplanned cost if it fails first).
    cost_done : float
        The companion of ``cost_planned`` above.
    added_cost : float
        Their difference: what the delay adds in expectation.
    weight : float
        The chance the delay happens (1, or the chance a visit is missed).
    expected_added_failure_probability : float
        The added risk and cost times ``weight``.
    expected_added_cost : float
        The companion of ``expected_added_failure_probability`` above.
    """

    age: float
    planned_in: float
    done_in: float
    delay: float
    failure_probability_planned: float
    failure_probability_done: float
    added_failure_probability: float
    cost_planned: float
    cost_done: float
    added_cost: float
    weight: float
    expected_added_failure_probability: float
    expected_added_cost: float


def delay_effect(
    part, age, planned_in, done_in, *, weight=1.0, discount_rate=0.0
) -> DelayEffect:
    """The work of ``NonRepairable.delay_effect`` (see there)."""
    from repyability.non_repairable import _failing_chance

    _require_closed_form(part, "delay_effect")
    age = _number(age, "age")
    planned_in = _number(planned_in, "planned_in")
    done_in = _number(done_in, "done_in")
    if done_in < planned_in:
        raise ValueError(
            f"done_in ({done_in:g}) must not be before planned_in "
            f"({planned_in:g}): a delay moves the work later."
        )
    weight = _number(weight, "the weight")
    if weight > 1.0:
        raise ValueError(f"The weight is a probability; got {weight!r}.")
    rate = _number(discount_rate, "discount_rate")
    _survival(part, age)  # refuses an age the life cannot be working at
    fail_planned = float(_failing_chance(part, age, planned_in))
    fail_done = float(_failing_chance(part, age, done_in))
    cost_planned = _single_cycle_cost(part, age, planned_in, rate)
    cost_done = _single_cycle_cost(part, age, done_in, rate)
    added_risk = fail_done - fail_planned
    added_cost = cost_done - cost_planned
    return DelayEffect(
        age,
        planned_in,
        done_in,
        done_in - planned_in,
        fail_planned,
        fail_done,
        added_risk,
        cost_planned,
        cost_done,
        added_cost,
        weight,
        weight * added_risk,
        weight * added_cost,
    )


def next_visit(visits, after: float) -> float:
    """The first of the visits at or after ``after``: an
    [`Opportunity`][repyability.Opportunity], or a list of times."""
    from repyability.maintenance._calendar import Opportunity

    if isinstance(visits, Opportunity):
        end = (
            after + 2.0 * visits.period
            if visits.period is not None
            else math.inf
        )
        found = visits.times(after, end)
    else:
        times = np.sort(checks.real_array(visits, "visits").ravel())
        found = times[times >= after]
    if len(found) == 0:
        raise ValueError(
            f"There is no visit at or after {after:g}: the visits end "
            "before it."
        )
    return float(found[0])


@dataclass
class SlackEffect(_ResultMapping):
    """What allowing a task to be done late costs: returned by
    [`NonRepairable.slack_effect`][repyability.NonRepairable.slack_effect].

    Attributes
    ----------
    interval : float
        The age at which the task (a replacement) is due.
    slack : float
        How late it may be done.
    risk_on_time : float
        The chance the part fails before the replacement, done at the due
        age and at the latest age allowed.
    risk_at_limit : float
        The companion of ``risk_on_time`` above.
    added_risk : float
        Their difference.
    cost_rate_on_time : float
        The long-run cost a unit of time of replacing at each age.
    cost_rate_at_limit : float
        The companion of ``cost_rate_on_time`` above.
    added_cost_rate : float
        Their difference: the most the tolerance costs, if the work is
        always as late as allowed.
    mean_cost_rate_late : float
        The long-run cost rate if each replacement is late by a time of its
        own, any between 0 and the slack as likely.
    """

    interval: float
    slack: float
    risk_on_time: float
    risk_at_limit: float
    added_risk: float
    cost_rate_on_time: float
    cost_rate_at_limit: float
    added_cost_rate: float
    mean_cost_rate_late: float


def slack_effect(part, interval, slack) -> SlackEffect:
    """The work of ``NonRepairable.slack_effect`` (see there)."""
    _require_closed_form(part, "slack_effect")
    interval = _number(interval, "interval", strict=True)
    slack = _number(slack, "slack")
    sf = part.reliability_function
    risk_on = 1.0 - float(np.ravel(sf(interval))[0])
    risk_at = 1.0 - float(np.ravel(sf(interval + slack))[0])
    rate_on = float(part._cost_rate(interval))
    rate_at = float(part._cost_rate(interval + slack))
    mean_late = (
        _cost_rate_when_late(part, interval, slack) if slack > 0.0 else rate_on
    )
    return SlackEffect(
        interval,
        slack,
        risk_on,
        risk_at,
        risk_at - risk_on,
        rate_on,
        rate_at,
        rate_at - rate_on,
        mean_late,
    )


def _cost_rate_when_late(part, interval: float, slack: float) -> float:
    """The long-run cost rate of replacements due at ``interval``, each
    late by a time of its own, any up to ``slack`` as likely: the mean cost
    of a cycle over its mean length. A replacement is still to come
    ``late`` after it was due with chance ``1 - late / slack``, and so much
    of the life lived then counts towards the length."""
    from repyability.non_repairable import _failing_chance
    from repyability.rbd._mean_lifetime import _integrate, model_knots

    survival = _survival(part, 0.0)
    knots = model_knots(part.reliability) - interval
    inside = knots[(knots > 0.0) & (knots < slack)]
    edges = np.concatenate(([0.0], inside, [slack]))

    def failed(late: np.ndarray) -> np.ndarray:
        return np.ravel(_failing_chance(part, 0.0, interval + late))

    def lived(late: np.ndarray) -> np.ndarray:
        return (1.0 - late / slack) * np.ravel(survival(interval + late))

    failing = float(_integrate(failed, edges)) / slack
    length = _discounted_length(part, 0.0, interval, 0.0) + float(
        _integrate(lived, edges)
    )
    return (part.cp * (1.0 - failing) + part.cu * failing) / length


# -- a part renewed at each service (UC-11) ----------------------------------


@dataclass
class RenewalForecast(_ResultMapping):
    """A part renewed on a plan, from its state now: returned by
    [`NonRepairable.renewal_forecast`][repyability.NonRepairable.renewal_forecast].

    Attributes
    ----------
    window : float
        The time ahead the forecast covers.
    age : float
        The part's age now.
    every : float
        The service interval.
    resets : bool
        Whether the services keep to fixed times (False) or each interval
        starts at the last renewal, planned or not (True).
    service_times : list of float
        The times from now of the services in the window.
    risk_before_service : list of float
        The chance of a failure before each of them: the first from the
        part's age now; each later one from a part new at the service
        before.
    expected_failures : float
        The expected number of failures in the window.
    expected_renewals : float
        The expected number of planned renewals in the window.
    expected_cost : float
        The expected cost in the window: failures at the unplanned cost,
        renewals at the planned cost.
    failure_probability_without_renewals : float
        The chance the part fails in the window with no planned renewal.
    expected_failures_without_renewals : float
        The expected failures in the window with no planned renewal.
    cost_rate : float
        The plan's long-run cost a unit of time.
    run_to_failure_cost_rate : float
        The long-run cost rate with no planned renewal.
    best_interval : float
        The part's best age replacement
        ([`optimal_replacement_policy`][repyability.NonRepairable.optimal_replacement_policy])
        and its cost rate; ``inf`` for an interval when renewing never
        pays.
    best_cost_rate : float
        The companion of ``best_interval`` above.
    worth_it : bool
        Whether the plan costs less than running to failure.
    """

    window: float
    age: float
    every: float
    resets: bool
    service_times: List[float]
    risk_before_service: List[float]
    expected_failures: float
    expected_renewals: float
    expected_cost: float
    failure_probability_without_renewals: float
    expected_failures_without_renewals: float
    cost_rate: float
    run_to_failure_cost_rate: float
    best_interval: float
    best_cost_rate: float
    worth_it: bool


def renewal_forecast(
    part, window, every, *, resets, age=0.0, since_renewal=None
) -> RenewalForecast:
    """The work of ``NonRepairable.renewal_forecast`` (see there)."""
    from repyability.rbd.node_state import NodeState

    _require_closed_form(part, "renewal_forecast")
    window = _number(window, "window", strict=True)
    every = _number(every, "every", strict=True)
    age = _number(age, "age")
    if not isinstance(resets, bool):
        raise TypeError(
            "resets must be True (each interval starts at the last "
            "renewal, planned or not) or False (the services keep to "
            f"fixed times); got {resets!r}."
        )
    if resets:
        if since_renewal is not None:
            raise ValueError(
                "A plan that resets has its services every interval after "
                "the last renewal, which is the part's age: give no "
                "since_renewal."
            )
        since = age
    else:
        since = age if since_renewal is None else since_renewal
        since = _number(since, "since_renewal")
    if since >= every:
        raise ValueError(
            f"The part is {since:g} into an interval of {every:g}: a "
            "service is due now or past. Give a time into the interval "
            "less than every."
        )
    first = every - since
    services = np.arange(first, window, every)
    from repyability.non_repairable import _failing_chance

    # The part's chance of failing before the first service, as failures
    # has it (from new, a unit dead on arrival counts), and a new unit's
    # before each later one.
    _survival(part, age)  # refuses an age the life cannot be working at
    risks = [float(_failing_chance(part, age, first))] if len(services) else []
    risks += [1.0 - float(np.ravel(part.reliability_function(every))[0])] * (
        max(len(services) - 1, 0)
    )
    if resets:
        unit = _unit(part, {"interval": every, "cost": part.cp})
        state = {"unit": NodeState(age=age)}
        events = unit.expected_events(window, state=state)
        failures = float(events.node_failures["unit"])
        renewals = float(events.node_preventive["unit"])
        cost = float(unit.expected_cost(window, state=state).mean)
    else:
        failures = _between_services(part, age, services, window)
        renewals = float(len(services))
        cost = part.cp * renewals + part.cu * failures
    bare = part.failures(window, age=age)
    policy = part.optimal_replacement_policy()
    if resets:
        plan_rate = float(part._cost_rate(every))
    else:
        plan_rate = (
            part.cp + part.cu * float(part.failures(every).expected_failures)
        ) / every
    rtf = float(part._run_to_failure_rate())
    return RenewalForecast(
        window,
        age,
        every,
        resets,
        [float(s) for s in services],
        risks,
        failures,
        renewals,
        cost,
        float(bare.probability),
        float(bare.expected_failures),
        plan_rate,
        rtf,
        float(policy.interval),
        float(policy.cost_rate),
        bool(plan_rate < rtf),
    )


def _between_services(part, age: float, services, window: float) -> float:
    """The expected failures over ``window`` of a part ``age`` old, renewed
    at the ``services`` whatever its age: from new after each, so those of
    each stretch between them are a count of its own."""
    lengths = np.diff(np.r_[0.0, services, window])
    failures = float(part.failures(lengths[0], age=age).expected_failures)
    if len(services):
        new = part.failures(lengths[1:]).expected_failures
        failures += float(np.sum(new))
    return failures


# -- an age replacement's present value (Fox, 1966) --------------------------


@dataclass
class AgeReplacementValue(_ResultMapping):
    """What an age-replacement policy costs a part for good, discounted:
    returned by
    [`NonRepairable.age_replacement_value`][repyability.NonRepairable.age_replacement_value].

    In plain terms: replace the part at ``age`` or when it fails, as often
    as it takes, forever; ``npv`` is what all those replacements cost,
    counted at what they are worth now, and ``eac`` the steady cost per
    unit time worth the same. With no discounting ``eac`` is the long-run
    cost rate, and ``npv`` is endless.

    Attributes
    ----------
    age : float
        The replacement age.
    discount_rate : float
        The continuous discount rate per unit time (0: none).
    npv : float
        The present value of all the replacements from a new part (a cost,
        positive); ``inf`` with no discounting.
    eac : float
        The equivalent annual cost: ``discount_rate * npv``, per unit of
        time; with no discounting, the long-run cost rate.
    cycle_cost : float
        The present value of the first cycle's replacement: ``cu`` at a
        failure, ``cp`` at ``age``, each discounted to when it falls.
    """

    age: float
    discount_rate: float
    npv: float
    eac: float
    cycle_cost: float


def _cycle(part, until: float, rate: float, age: float = 0.0):
    """A part ``age`` old (0: a new one, which may be dead on arrival)
    kept to a planned replacement ``until`` from now (``inf``: run to
    failure), discounted at ``rate``: the chance of reaching it,
    discounted to then (``kept``), of failing before it, discounted to
    when it does (``failed``: with ``M`` the discounted mean time up,
    ``1 - kept - rate * M``, by parts), and ``M`` itself."""
    from repyability.non_repairable import _failing_chance

    failing = float(_failing_chance(part, age, until))
    length = _discounted_length(part, age, until, rate)
    if math.isinf(until):
        kept = 0.0
    else:
        kept = math.exp(-rate * until) * (1.0 - failing)
    if rate == 0.0:
        return kept, failing, length
    return kept, max(1.0 - kept - rate * length, 0.0), length


def _cycle_value(part, age: float, rate: float, cp: float, cu: float):
    """A new part's first cycle under replacement at ``age``: its present
    cost (``cp`` at ``age``, ``cu`` at a failure first, each discounted to
    when it falls) and its discounted length ``M(age)``."""
    kept, failed, length = _cycle(part, age, rate)
    return cu * failed + cp * kept, length


def cycle_eac(
    part,
    age: float,
    rate: float,
    *,
    failure_cost: float,
    planned_cost: float = 0.0,
    downtime: float = 0.0,
    repair: float = 0.0,
    planned: float = 0.0,
) -> float:
    """The equivalent annual cost of replacing ``part`` at ``age``
    (``inf``: running it to failure) at the continuous discount rate
    ``rate`` (0: the long-run cost rate), over its renewal cycle (Fox,
    1966): the one definition, which a part alone and a diagram's
    component both take.

    Every category of a unit's own: ``failure_cost`` at each failure,
    ``planned_cost`` at each planned replacement, and its own
    ``downtime`` per unit of time over the discounted repair time
    ``repair`` and the discounted time of the planned work ``planned``,
    which lengthen the cycle (0 for work in no time)."""
    kept, failed, length = _cycle(part, age, rate)
    cycle = failed * (failure_cost + downtime * repair) + kept * (
        planned_cost + downtime * planned
    )
    return cycle / (length + failed * repair + kept * planned)


def age_replacement_value(
    part, age, *, discount_rate: float = 0.0
) -> AgeReplacementValue:
    """See ``NonRepairable.age_replacement_value``."""
    part._require_costs()
    if not (checks.is_number(age) and 0.0 < float(age) < math.inf):
        raise ValueError(
            f"age must be a finite number, more than 0; got {age!r}."
        )
    age = float(age)
    rate = _number(discount_rate, "discount_rate")
    cycle, length = _cycle_value(part, age, rate, part.cp, part.cu)
    if rate == 0.0:
        # Renewal reward: the cost of a cycle over its mean length.
        return AgeReplacementValue(age, rate, math.inf, cycle / length, cycle)
    # Fox (1966): the cycle's cost over 1 - L, where L, the cycle's
    # discount, is 1 - rate * length.
    npv = cycle / (rate * length)
    return AgeReplacementValue(age, rate, npv, rate * npv, cycle)


# -- the discounted optimum (Fox, 1966) --------------------------------------

#: The search's ages: a grid this many points a decade, over
#: ``DECADES`` decades below the oldest age that matters.
POINTS_A_DECADE = 500
DECADES = 6
#: Where the search stops: the age by which a unit has all but
#: surely failed, or by which a cost is discounted to ``exp(-REACH)``.
REACH = 40.0
FAILED_BY = 1e-12


def discount_rate(value, name: str = "discount_rate") -> float:
    """A continuous discount rate per unit of time, at least 0."""
    return _number(value, name)


def _discounted_rates(cp, cu, ages, R, rate):
    """The equivalent annual cost of age replacement at each of ``ages``
    (increasing, from 0), ``R`` the survival there: the discounted cycle
    length and failures by the cumulative trapezoidal rule. At rate 0 it
    is ``_cost_rates`` (the long-run cost rate); ``inf`` at age 0."""
    disc = np.exp(-rate * ages)
    kept = disc * R
    length = np.concatenate(
        [[0.0], np.cumsum(np.diff(ages) * (kept[1:] + kept[:-1]) / 2.0)]
    )
    failed = (1.0 - R[0]) + np.concatenate(
        [[0.0], np.cumsum(-np.diff(R) * (disc[1:] + disc[:-1]) / 2.0)]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = (cu * failed + cp * kept) / length
    rates[0] = np.inf
    return rates


def _scale(part) -> float:
    from repyability.rbd._model_utils import MODEL_ERRORS, failure_time_scale

    try:
        scale = failure_time_scale(part.reliability)
    except MODEL_ERRORS:
        scale = math.nan
    if 0.0 < scale < math.inf:
        return scale
    return 1.0


def last_failure(part, chance: float, age: float = 0.0) -> float:
    """How long from now a part ``age`` old has failed by, but for a
    ``chance`` of the units that ever do: doubled from the life's own
    scale past it, then halved down to it."""
    lasting = _survival(part, age)
    never = float(lasting(math.inf))

    def failed(u: float) -> bool:
        return float(lasting(u)) - never <= chance * (1.0 - never)

    low, high = 0.0, _scale(part)
    while not failed(high):
        low, high = high, 2.0 * high
    for _ in range(40):
        middle = 0.5 * (low + high)
        if failed(middle):
            high = middle
        else:
            low = middle
    return high


def _reach(part, rate: float) -> float:
    """The oldest age that matters to a discounted cost: where the part
    has all but surely failed, or where a cost is discounted to
    ``exp(-REACH)``, whichever comes first."""
    sf = part.reliability_function
    upper = _scale(part)
    for _ in range(400):
        if rate * upper >= REACH:
            return REACH / rate
        if float(np.ravel(sf(upper))[0]) <= FAILED_BY:
            return upper
        upper *= 2.0
    return upper


def discounted_run_to_failure(part, rate: float, cu: float) -> float:
    """The equivalent annual cost of running to failure, discounted at
    ``rate`` (more than 0): ``cu`` at each failure, forever. With ``M``
    the integral of ``exp(-r t) R(t)`` to infinity, ``cu (1 - r M) / M``
    (the renewal sum ``cu L / (1 - L)`` with ``L = 1 - r M``, times
    ``r``)."""
    return cycle_eac(part, math.inf, rate, failure_cost=cu)


def discounted_optimum(part, rate: float, cp: float, cu: float):
    """The replacement age that minimises the equivalent annual cost of
    age replacement at the continuous discount rate ``rate`` (more than
    0), and that cost: ``(inf, run-to-failure cost)`` where no age beats
    running to failure (by more than one part in a million).

    A non-parametric estimate is scanned on its own grid (to its last time
    point), as the undiscounted search is; any other life as
    ``cheapest_age`` says."""
    if part.model_parameterization == "non-parametric":
        knots = part._knots
        ages = np.union1d(np.linspace(0.0, knots[-1], 10001), knots)
        R = np.ravel(np.asarray(part.reliability_function(ages), dtype=float))
        rates = _discounted_rates(cp, cu, ages, R, rate)
        i = int(np.nanargmin(rates))
        return float(ages[i]), float(rates[i])

    def eac(t: float) -> float:
        return cycle_eac(part, t, rate, failure_cost=cu, planned_cost=cp)

    return cheapest_age(
        part, rate, cp, cu, eac, discounted_run_to_failure(part, rate, cu)
    )


def cheapest_age(part, rate: float, cp: float, cu: float, cost, to_failure):
    """The replacement age with the least ``cost``, a function of the age
    (at a discount ``rate`` its equivalent annual cost, at 0 its long-run
    cost rate), and that cost: ``(inf, to_failure)`` where no age beats
    running to failure, which costs ``to_failure``, by more than one part
    in a million.

    The cost may dip more than once, or lie flat far from its least, so it
    is scanned: on a grid of ages from the first a unit is at all likely to
    fail by to the oldest that matters (``_ages_to_scan``), the cycle's
    length and failures by the trapezoidal rule. The cheapest is refined
    between its neighbours by a bounded search on ``cost`` itself."""
    ages = _ages_to_scan(part, _reach(part, rate), POINTS_A_DECADE)
    with np.errstate(all="ignore"):
        R = np.ravel(np.asarray(part.reliability.sf(ages), dtype=float))
    R = np.clip(np.nan_to_num(R, nan=0.0), 0.0, 1.0)
    i = int(np.nanargmin(_discounted_rates(cp, cu, ages, R, rate)))
    least, age, found = _refined(part, ages, i, cost)
    if found is not None:
        part.optimisation_results = found
    if not least < to_failure * (1.0 - 1e-6):
        return math.inf, to_failure
    return age, least


def _offset(part) -> float:
    """The age before which no unit fails, where the life has one."""
    model = part.reliability
    if not getattr(model, "offset", False):
        return 0.0
    return max(float(getattr(model, "gamma", 0) or 0), 0.0)


def spread_ages(part, upper: float, density: int) -> np.ndarray:
    """Ages over a part's whole life up to ``upper``, ``density`` a decade
    from the first a unit is at all likely to fail by (over ``DECADES``
    decades at least), and its offset."""
    from repyability.rbd._mean_lifetime import model_knots

    knots = model_knots(part.reliability)
    knots = knots[(knots > 0.0) & (knots < upper)]
    lower = min(upper * 10.0**-DECADES, knots.min(initial=upper))
    points = math.ceil(density * math.log10(upper / lower)) + 1
    ages = np.geomspace(lower, upper, points)
    offset = _offset(part)
    return np.union1d(ages, [offset]) if 0.0 < offset < upper else ages


def _ages_to_scan(part, upper: float, density: int) -> np.ndarray:
    """The ages a search over a part's whole life looks at: 0, then
    ``spread_ages``, with the model's knots."""
    from repyability.rbd._mean_lifetime import model_knots

    knots = model_knots(part.reliability)
    knots = knots[(knots >= 0.0) & (knots < upper)]
    ages = np.union1d(spread_ages(part, upper, density), knots)
    return np.union1d(ages, [0.0])


def _refined(part, ages: np.ndarray, i: int, cost) -> tuple:
    """The least of ``cost`` about ``ages[i]``, the cheapest of the ages
    looked at, and its age, by a bounded search between its neighbours
    (and the search's own result, None where they are one). An offset
    among them is tried itself: it is a kink, which the search can stop
    short of."""
    from scipy.optimize import minimize_scalar

    lo, hi = float(ages[max(i - 1, 1)]), float(ages[min(i + 1, ages.size - 1)])
    tried, found = [float(ages[i])], None
    offset = _offset(part)
    if offset > 0.0 and lo <= offset <= hi:
        tried.append(offset)
    with np.errstate(all="ignore"):
        if hi > lo:
            found = minimize_scalar(
                cost,
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-10 * hi},
            )
            tried.append(float(found.x))
        least, age = min((cost(t), t) for t in tried)
    return least, age, found
