"""A single part: when to replace it, what waiting costs, how many failures
and how much money the windows ahead bring."""

import functools
import math

import numpy as np
import surpyval as surv

from repyability import NonRepairable
from repyability.tests.accuracy.lives import (
    Life,
    a_life,
    edges,
    halved,
    integral,
    least,
    summed,
)
from repyability.tests.accuracy.standard import Answer, drawn, problem

SUMS = "the textbook's integrals, summed by Gauss's rule (lives.integral)"


def prices(rng) -> tuple:
    """A planned and an unplanned cost, the unplanned from 1 to 1e6 and the
    planned from all but nothing of it to nearly all."""
    unplanned = float(10 ** rng.uniform(0, 6))
    return unplanned * float(min(10 ** rng.uniform(-4, 0), 0.99)), unplanned


def a_rate(rng) -> float:
    """A discount rate an hour: none, or up to 20% a year."""
    if rng.random() < 0.4:
        return 0.0
    return math.log1p(float(rng.uniform(0.005, 0.2))) / 8760


def eac(life: Life, planned: float, unplanned: float, rate: float, age: float):
    """The equivalent cost rate of replacing at ``age`` (``inf``: never) or
    at a failure: what a cycle costs over how long it lasts, both
    discounted."""
    until = min(age, life.ends)
    paid = unplanned * life.failures_to(until, rate)
    lasted = life.time_to(until, rate)
    if age > until and life.never:
        # The units that never fail go on, for ever or until the age.
        left = 1 / rate if rate else math.inf
        if math.isfinite(age):
            left = -math.expm1(-rate * (age - until)) / rate if rate else (
                age - until
            )
        lasted += life.never * math.exp(-rate * until) * left
    if math.isfinite(age):
        paid += planned * math.exp(-rate * age) * float(life.lasts(age))
    return paid / lasted


def least_eac(life: Life, planned: float, unplanned: float, rate: float):
    """The best age and its equivalent cost rate, over all ages: tried at
    every piece's end from a ten-thousandth of the mean life on, then
    closed in on."""
    until = life.ends
    low = min(1e-4 * life.mean, until / 10)
    ages = np.unique(np.r_[edges(0, until, life.offset, decade=60)])

    def discounted(f):
        return lambda u: np.exp(-rate * u) * f(u)

    lasted = np.cumsum(summed(discounted(life.lasts), ages))
    failed = rate * np.cumsum(summed(discounted(life.failed), ages))
    ages = ages[1:]
    now = np.exp(-rate * ages)
    failed += now * life.failed(ages)
    paid = unplanned * failed + planned * now * life.lasts(ages)
    found = np.where(ages >= low, paid / lasted, np.inf)
    i = int(np.argmin(found))
    near = ages[max(i - 1, 0)], ages[min(i + 1, len(ages) - 1)]
    return least(
        lambda t: eac(life, planned, unplanned, rate, t), *near, points=5
    )


def at_an_age(part, life: Life, costs: tuple, rate: float, age: float):
    """What replacing at ``age`` costs, each way the package says it."""
    cycle = life.time_to(age)
    yield Answer(
        "NonRepairable.avg_replacement_time",
        lambda: part.avg_replacement_time(age),
        cycle,
    )
    yield Answer(
        "NonRepairable.cost_rate",
        lambda: part.cost_rate(age),
        eac(life, *costs, 0.0, age),
    )
    value = functools.cache(
        lambda: part.age_replacement_value(age, discount_rate=rate)
    )
    right = eac(life, *costs, rate, age)
    said = "NonRepairable.age_replacement_value "
    yield Answer(said + "eac", lambda: value().eac, right)
    if rate:
        yield Answer(said + "npv", lambda: value().npv, right / rate)
    yield Answer(
        said + "cycle_cost",
        lambda: value().cycle_cost,
        right * life.time_to(age, rate),
    )


@drawn(SUMS)
def replaced_at_an_age(rng):
    """A part replaced at an age or at its failure: what any age costs, and
    the best one."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    costs = prices(rng)
    rate = a_rate(rng)
    part = NonRepairable(
        life.model(), planned_cost=costs[0], unplanned_cost=costs[1]
    )
    for age in life.mean * 10 ** rng.uniform(-2, 1, 3):
        yield from at_an_age(part, life, costs, rate, float(age))
    if life.never and not rate:
        return  # never replacing costs nothing a year in the long run
    ever = eac(life, *costs, rate, math.inf)
    best = min(least_eac(life, *costs, rate)[1], ever)
    policy = functools.cache(
        lambda: part.optimal_replacement_policy(discount_rate=rate)
    )

    said = "NonRepairable.optimal_replacement_policy "
    yield Answer(
        said + "interval",
        lambda: eac(life, *costs, rate, policy().interval),
        best,
    )
    if rate:
        yield Answer(said + "eac", lambda: policy().eac, best)
        yield Answer(said + "npv", lambda: policy().npv, best / rate)
    else:
        yield Answer(said + "cost_rate", lambda: policy().cost_rate, best)
