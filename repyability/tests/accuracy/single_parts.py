"""A single part: when to replace it, what waiting costs, how many failures
and how much money the windows ahead bring."""

import dataclasses
import functools
import itertools
import math

import numpy as np
import surpyval as surv
from scipy import special
from surpyval import JointFrailty
from surpyval.recurrent import CoxLewis, CrowAMSAA

from repyability import (
    DegradingNode,
    MarkovComponent,
    NonRepairable,
    Opportunities,
    Opportunity,
    Repairable,
    RepairOrReplace,
    StandbyModel,
    failure_finding,
    failure_finding_window,
    layered_cost_rate,
    minimal_repair_time_to_nth_failure,
    on_condition,
    optimal_failure_finding_interval,
    optimal_layered_visits,
    optimal_on_condition_interval,
    run_to_failure,
    scheduled_replacement,
    total_cost_by_window,
)
from repyability.tests.accuracy.chain import Chain, averages
from repyability.tests.accuracy.lives import (
    Fleet,
    Life,
    Replaced,
    a_gamma_life,
    a_life,
    counted,
    drawn_again,
    edges,
    few_digits,
    halved,
    in_a_row,
    integral,
    least,
    on_dates,
    on_shuts,
    one_after_another,
    replacements,
    summed,
    together,
    unseen,
    with_the_dead,
    working,
)
from repyability.tests.accuracy.repairable import SHAPES, a_time, drawn_times
from repyability.tests.accuracy.standard import (
    RANGE,
    SMALLEST,
    Answer,
    drawn,
    problem,
    within,
)
from repyability.tests.accuracy.systems import System, Unit

#: How often a part is replaced, looked at or visited.
EVERY = "planned interval, in mean lives"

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


def fields(result: str, ask, right: dict, **sizes):
    """An answer for each field ``right`` names of the result that ``ask``
    gives, which is asked for once."""
    once = functools.cache(ask)
    for name, value in right.items():
        yield Answer(
            f"{result} {name}",
            functools.partial(lambda name: getattr(once(), name), name),
            value,
            size=sizes.get(name),
        )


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
            left = (
                -math.expm1(-rate * (age - until)) / rate
                if rate
                else (age - until)
            )
        lasted += life.never * math.exp(-rate * until) * left
    if math.isfinite(age):
        paid += planned * math.exp(-rate * age) * float(life.lasts(age))
    return paid / lasted


def ahead(life: Life, rate: float, age: float = 0.0) -> tuple:
    """Times from now, closely spaced; and for a part ``age`` old, by each:
    its chance of lasting, of failing and its mean time in service, all
    discounted to now."""
    held = float(life.lasts(age)) if age else 1.0
    times = edges(0, life.ends - age, life.offset - age, decade=60)

    def by(f):
        return np.cumsum(summed(lambda u: np.exp(-rate * u) * f(u), times))

    served = by(lambda u: life.lasts(age + u) / held)
    failed = rate * by(lambda u: 1 - life.lasts(age + u) / held)
    times = times[1:]
    now, lasts = np.exp(-rate * times), life.lasts(age + times) / held
    return times, now * lasts, now * (1 - lasts) + failed, served


def least_eac(life: Life, planned: float, unplanned: float, rate: float):
    """The best age and its equivalent cost rate, over all ages: tried at
    every piece's end, then closed in on."""
    ages, lasting, failed, served = ahead(life, rate)
    i = int(np.argmin((unplanned * failed + planned * lasting) / served))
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


@problem(
    "HBK/ReliaSoft, 'Optimum Preventive Maintenance Replacement Time', "
    "hbkworld.com: its worked example"
)
def a_published_replacement_age():
    """A life of a Weibull's shape 2.5 and scale 1,000 hours, a planned
    replacement at 1 and an unplanned one at 5: replaced at 493 hours, for
    0.003462 an hour."""
    part = NonRepairable(
        surv.Weibull.from_params([1000.0, 2.5]),
        planned_cost=1.0,
        unplanned_cost=5.0,
    )
    yield Answer(
        "NonRepairable.find_optimal_replacement",
        part.find_optimal_replacement,
        493.0,
    )
    yield from fields(
        "NonRepairable.optimal_replacement_policy",
        part.optimal_replacement_policy,
        {"interval": 493.0, "cost_rate": 0.003462},
    )


@problem("each price written out")
def a_job_at_a_stop():
    """A replacement of 1,200 that takes 6 hours, at a weekly stop of 8 or
    a shift change of 4, on any other day, or after a failure, which costs
    4,200 and stops the plant for 18 hours; an hour's stop costs 2,500."""
    stops = Opportunities(
        [
            Opportunity("stop", period=168.0, duration=8.0),
            Opportunity("shift", period=24.0, duration=4.0),
        ]
    )
    ask = functools.cache(
        lambda: NonRepairable.opportunity_prices(
            stops,
            replacement_cost=1200.0,
            replacement_duration=6.0,
            failure_cost=4200.0,
            failure_duration=18.0,
            downtime_cost=2500.0,
        )
    )
    yield Answer(
        "NonRepairable.opportunity_prices",
        lambda: [row.price for row in ask().rows if row.used],
        [1200.0, 1200.0 + 6 * 2500.0, 4200.0 + 18 * 2500.0],
    )


@problem("closed forms of a constant failure rate")
def a_part_that_does_not_wear():
    """A part that fails at random, every 1,000 hours on average: replacing
    it as planned every 500 hours only costs, and what a test every 500
    hours, or a look every 200 for a warning of 100, can find."""
    rate, every, planned, unplanned = 1e-3, 500.0, 100.0, 300.0
    part = NonRepairable(
        surv.Exponential.from_params([rate]),
        planned_cost=planned,
        unplanned_cost=unplanned,
    )
    fails = -math.expm1(-rate * every)
    cycle = fails / rate
    cost = (planned * (1 - fails) + unplanned * fails) / cycle
    yield Answer(
        "NonRepairable.cost_rate", lambda: part.cost_rate(every), cost
    )
    yield Answer(  # never: none a unit of time
        "NonRepairable.find_optimal_replacement",
        lambda: 1 / part.find_optimal_replacement(),
        0.0,
    )
    yield from fields(
        "scheduled_replacement",
        lambda: scheduled_replacement(part, every),
        {
            "failure_probability": fails,
            "mean_cycle": cycle,
            "failure_rate": rate,
            "replacement_rate": (1 - fails) / cycle,
            "saving_rate": unplanned * rate - cost,
        },
    )
    yield from fields(
        "NonRepairable.failures",
        lambda: part.failures(2000.0, age=700.0),
        {"expected_failures": 2.0, "probability": -math.expm1(-2.0)},
    )
    down = 1 - cycle / every
    yield from fields(
        "failure_finding",
        lambda: failure_finding(part, every),
        {
            "mean_unavailability": down,
            "failures_found_rate": fails / every,
            "mean_time_to_find": down * every / fails,
        },
    )
    yield from fields(
        "on_condition",
        lambda: on_condition(100.0, 200.0, onset_rate=rate),
        {"detection_probability": 0.5, "failure_rate": rate / 2},
    )


@problem(
    "closed forms of the power law: Barlow and Hunter, 'Optimum Preventive "
    "Maintenance Policies', Operations Research 8 (1960), policy II"
)
def an_overhaul_of_a_mended_unit():
    """A unit mended as it was for 200 at each failure, its failures going
    as the square of its age (one by 1,000 hours): overhauled for 5,000."""
    mend, overhaul, scale, power = 200.0, 5000.0, 1000.0, 2.0
    unit = Repairable(CrowAMSAA.from_params([scale, power]))
    unit.set_repair_and_overhaul_costs(cr=mend, co=overhaul)
    best = scale * (overhaul / (mend * (power - 1))) ** (1 / power)
    yield Answer(
        "Repairable.find_optimal_overhaul_interval",
        unit.find_optimal_overhaul_interval,
        best,
    )
    yield Answer(
        "Repairable.optimal_overhaul_policy",
        lambda: unit.optimal_overhaul_policy().cost_rate,
        2 * overhaul / best,
    )
    # The n-th failure comes on average at scale * gamma(n + 1/2) / (n-1)!.
    yield Answer(
        "Repairable.expected_time_to_nth_failure",
        lambda: [unit.expected_time_to_nth_failure(n) for n in (1, 2, 10)],
        [
            scale * math.gamma(n + 0.5) / math.factorial(n - 1)
            for n in (1, 2, 10)
        ],
    )


@problem("closed forms of constant failure rates")
def steady_units_and_their_spares():
    """A unit that lasts 1,000 hours and a spare like it, cold or ageing
    half as fast, with a switch that may fail; and a unit that wears
    through two stages, 1,000 and 500 hours long."""
    rate, times = 1e-3, np.array([10.0, 500.0, 2000.0, 8000.0])
    unit, x = surv.Exponential.from_params([rate]), rate * times
    # The second takes over from the first with the chance ``sure``, and has
    # died waiting by ``t`` with the chance ``1 - exp(-idle * x)``.
    for sure, idle in ((1.0, 0.0), (0.9, 0.0), (0.9, 0.5)):
        spared = -np.expm1(-idle * x) / idle if idle else x
        lasts = np.exp(-x) * (1 + sure * spared)
        pair = StandbyModel(
            [unit, unit], switching_probability=sure, dormancy_factor=idle
        )
        yield from lasting(
            StandbyModel,
            "warm" if idle else "cold",
            functools.partial(lambda pair: pair, pair),
            times,
            1 - lasts,
            lasts,
            (1 + sure / (1 + idle)) / rate,
        )
    slow, fast = 1e-3, 2e-3
    stages = (surv.Exponential.from_params([r]) for r in (slow, fast))
    worn = DegradingNode(list(zip((100.0, 50.0), stages)))
    lasts = 2 * np.exp(-slow * times) - np.exp(-fast * times)
    yield from lasting(
        DegradingNode,
        "",
        lambda: worn,
        times,
        np.expm1(-slow * times) ** 2,
        lasts,
        1 / slow + 1 / fast,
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


def fails_within(life: Life, t: float, age: float = 0.0) -> float:
    """The chance that a part ``age`` old and working (or put in now, if
    that is 0) fails within ``t``."""
    if not age:
        return float(life.failed(t))
    if life.failed(age) < 0.5:
        gone = life.failed(age + t) - life.failed(age)
    else:
        gone = life.lasts(age) - life.lasts(age + t)
    return float(gone / life.lasts(age))


def an_age(rng, life: Life) -> float:
    """New, one time in three, or an age that one in a million reach."""
    if rng.random() < 1 / 3:
        return 0.0
    while True:
        age = life.mean * float(10 ** rng.uniform(-1.5, 0.6))
        if life.lasts(age) > 1e-6:
            return age


STEPS = "the renewal equation, a small step at a time (lives.Replaced)"


@drawn(STEPS)
def failures_from_an_age(rng):
    """The failures of a part, replaced in no time, over a window from its
    age now, and the longest window within a limit."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    unplanned = prices(rng)[1]
    age = an_age(rng, life)
    part = NonRepairable(life.model(), unplanned_cost=unplanned)
    window = life.mean * float(10 ** rng.uniform(-3, 2))
    ahead = functools.cache(lambda: part.failures(window, age=age))
    number = replacements(life, window, age)[0]
    said = "NonRepairable.failures "
    yield Answer(
        said + "probability",
        lambda: ahead().probability,
        fails_within(life, window, age),
    )
    yield Answer(
        said + "expected_failures", lambda: ahead().expected_failures, number
    )
    yield Answer(
        said + "expected_cost",
        lambda: ahead().expected_cost,
        unplanned * number,
    )
    # The limits, where the part does come to them.
    least_chance = 0.0 if age else life.dead
    most = fails_within(life, life.ends, age)
    limit = least_chance + (most - least_chance) * float(
        10 ** rng.uniform(-4, -0.01)
    )

    def reached() -> float:
        """The chance over the window it gives: anywhere from there to the
        next number after, where a life may start to fail steeply."""
        given = part.failures(age=age, target_failure_probability=limit)
        window, after = given.window, np.spacing(age + given.window)
        low, high = (
            fails_within(life, w, age) for w in (window, window + after)
        )
        return float(np.clip(limit, low, high))

    if limit > 0:  # (Of an age that only those that never fail come to, 0.)
        yield Answer(said + "target_failure_probability", reached, limit)
    at_once = 0.0 if age else life.dead / (1 - life.dead)
    # (Sooner or later a unit that never fails is in, and costs no more.)
    in_all = most / life.never if life.never else math.inf
    some = at_once + 1e-8 < number < (1 - 1e-6) * in_all
    if some and rng.random() < 0.5:
        yield Answer(
            said + "target_expected_cost",
            lambda: unplanned
            * replacements(
                life,
                part.failures(
                    age=age, target_expected_cost=unplanned * number
                ).window,
                age,
            )[0],
            unplanned * number,
        )


@drawn("every state followed (chain.Chain)")
def failures_mended_in_their_own_time(rng):
    """The failures over times ahead of a part whose replacements take
    time, from its age now."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    life = a_time(rng, mean)
    repair = a_time(rng, mean * float(10 ** rng.uniform(-5, 0)), most=3)
    age = mean * float(rng.uniform(0, 2)) if rng.random() < 0.5 else 0.0
    unit, (names, wired, votes) = Unit(life, repair, age=age), SHAPES["one"]
    system = System(dict.fromkeys(names, unit), wired, votes, mean / 32)
    steps = drawn_times(rng, 1000, 32)[1:]
    seen = system.chain().follow(np.r_[0, steps], system.step)
    unplanned = prices(rng)[1]
    part = NonRepairable(
        life.model(), repair.model(), unplanned_cost=unplanned
    )
    ahead = functools.cache(
        lambda: part.failures(steps * system.step, age=age)
    )
    number = seen.count((names[0], "failures"))[1:]
    yield Answer(
        "NonRepairable.failures expected_failures",
        lambda: ahead().expected_failures,
        number,
    )
    yield Answer(
        "NonRepairable.failures expected_cost",
        lambda: ahead().expected_cost,
        unplanned * number,
    )


def kept(
    life: Life, age: float, until: float, price: float, unplanned: float, rate
) -> tuple:
    """What keeping a part ``age`` old for ``until`` more and replacing it
    then at ``price`` costs, with its replacement at a failure before then;
    and its mean time in service. Both are discounted to now."""
    held, beyond = float(life.lasts(age)) if age else 1.0, 0.0
    if math.isinf(until):
        until = life.ends  # (No planned price is paid so late.)
        if life.never:  # Those left then serve for ever.
            each = math.exp(-rate * until) / rate if rate else math.inf
            beyond = life.never / held * each
    kink = life.offset - age
    lasting = math.exp(-rate * until) * (1 - fails_within(life, until, age))
    failing = math.exp(-rate * until) * fails_within(life, until, age)
    served = beyond + integral(
        lambda u: np.exp(-rate * u) * life.lasts(age + u) / held,
        0,
        until,
        kink,
    )
    if rate:

        def gone(u):
            return np.exp(-rate * u) * (1 - life.lasts(age + u) / held)

        failing += rate * integral(gone, 0, until, kink)
    return price * lasting + unplanned * failing, served


@drawn(SUMS)
def done_late(rng):
    """A planned replacement put off, waiting for a visit, missing one, and
    the slack a plan may allow."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    costs = prices(rng)
    rate = a_rate(rng)
    age = an_age(rng, life)
    part = NonRepairable(
        life.model(), planned_cost=costs[0], unplanned_cost=costs[1]
    )
    soon, late = np.sort(life.mean * 10 ** rng.uniform(-3, 1, 2))
    chance = float(rng.uniform(0.01, 1))
    period = float(late - soon) * float(rng.uniform(0.2, 1.5))
    visit = math.ceil(soon / period) * period
    asked = {
        "NonRepairable.delay_effect": (
            late,
            chance,
            lambda: part.delay_effect(
                age, soon, late, weight=chance, discount_rate=rate
            ),
        ),
        "NonRepairable.cost_of_missed_visit": (
            late,
            chance,
            lambda: part.cost_of_missed_visit(
                age, soon, late, miss_probability=chance, discount_rate=rate
            ),
        ),
        "NonRepairable.cost_of_waiting_for_visit": (
            visit,
            1.0,
            lambda: part.cost_of_waiting_for_visit(
                age,
                soon,
                Opportunity("visit", period=period),
                discount_rate=rate,
            ),
        ),
    }
    for name, (done, weight, ask) in asked.items():
        found = functools.cache(ask)
        risks = [fails_within(life, float(t), age) for t in (soon, done)]
        paid = [
            kept(life, age, float(t), *costs, rate)[0] for t in (soon, done)
        ]
        for field, right, size in (
            ("failure_probability_planned", risks[0], None),
            ("failure_probability_done", risks[1], None),
            ("added_failure_probability", risks[1] - risks[0], risks[1]),
            ("cost_planned", paid[0], None),
            ("cost_done", paid[1], None),
            ("added_cost", paid[1] - paid[0], max(paid)),
            ("expected_added_cost", weight * (paid[1] - paid[0]), max(paid)),
        ):
            yield Answer(
                f"{name} {field}",
                functools.partial(lambda f, a: getattr(f(), a), found, field),
                right,
                size=size,
            )
    interval, slack = float(soon), float(late - soon)
    slipped = functools.cache(lambda: part.slack_effect(interval, slack))
    on_time, at_limit = (eac(life, *costs, 0.0, t) for t in (soon, late))
    # Each replacement late by its own time, drawn evenly: the mean cost of
    # a cycle over its mean length.
    lasting = integral(life.lasts, soon, late, life.offset) / slack
    served = life.time_to(soon) + integral(
        lambda t: (late - t) / slack * life.lasts(t), soon, late, life.offset
    )
    mean = (costs[1] - (costs[1] - costs[0]) * lasting) / served
    said = "NonRepairable.slack_effect "
    for field, right, size in (
        ("risk_on_time", float(life.failed(soon)), None),
        ("risk_at_limit", float(life.failed(late)), None),
        ("cost_rate_on_time", on_time, None),
        ("cost_rate_at_limit", at_limit, None),
        ("added_cost_rate", at_limit - on_time, max(on_time, at_limit)),
        ("mean_cost_rate_late", mean, None),
    ):
        yield Answer(
            said + field,
            functools.partial(lambda a: getattr(slipped(), a), field),
            right,
            size=size,
        )


def on_a_grid(rng, life: Life, most: int = 40) -> tuple:
    """A plan and a part on it, all in whole numbers of one step (and so
    is an offset of its life): the step, the interval between planned
    replacements, the part's age and a time ahead, each a float."""
    every = int(rng.integers(2, 13))
    step = life.mean * float(10 ** rng.uniform(-2, 1)) / every
    # (As far as 30 lives, or 5 of the widest, whose steps are the smallest.)
    far = 30 if life.spread < 1.5 else 5
    step = min(step, far * life.mean / most)
    if life.offset:
        step = life.offset / max(1, round(life.offset / step))
    age = int(rng.integers(0, every)) if rng.random() < 0.7 else 0
    while life.lasts(age * step) < 1e-6:
        age -= 1
    ahead = int(rng.integers(1, most))
    return step, every * step, age * step, ahead * step


@drawn(STEPS)
def the_next_one(rng):
    """The next planned replacement of a part on a plan: skipped or not
    just after a failure, and, from any age, done now, put off, moved to a
    shut or skipped."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    planned, unplanned = prices(rng)
    rate = a_rate(rng)
    step, every, age, _ = on_a_grid(rng, life)
    part = NonRepairable(
        life.model(), planned_cost=planned, unplanned_cost=unplanned
    )

    def failing(time, age=0.0):
        """What the failures up to a time from now cost."""
        if not time:
            return 0.0
        steps = time / step
        unit = step if math.isclose(steps, round(steps) or 1) else None
        return unplanned * replacements(life, time, age, rate, unit=unit)[0]

    # A plan that starts again at each replacement: the first cycle to the
    # next planned replacement or to the one after, then the plan for ever.
    def cycle(until):
        paid = unplanned * life.failures_to(until, rate)
        paid += planned * math.exp(-rate * until) * float(life.lasts(until))
        return paid, life.time_to(until, rate)

    (once, lasts), (twice, longer) = cycle(every), cycle(2 * every)
    gone = once / lasts  # the plan's cost a unit of (discounted) time
    said = "NonRepairable.skip_next_replacement "
    skip = functools.cache(
        lambda: part.skip_next_replacement(
            every, resets=True, discount_rate=rate
        )
    )
    yield Answer(
        said + "npv, resets",
        lambda: skip().npv,
        gone * longer - twice,
        size=twice,
    )
    if rate:
        yield Answer(
            said + "replace, resets", lambda: skip().replace, gone / rate
        )
        yield Answer(
            said + "skip, resets",
            lambda: skip().skip,
            twice + gone * (1 / rate - longer),
        )
    # A plan on fixed times.
    due = float(rng.integers(1, round(every / step) + 1)) * step
    fixed = functools.cache(
        lambda: part.skip_next_replacement(
            every, resets=False, time_to_next=due, discount_rate=rate
        )
    )
    then = math.exp(-rate * due)
    done = failing(due) + then * (planned + failing(every))
    skipped = failing(due + every)
    yield Answer(said + "replace, fixed", lambda: fixed().replace, done)
    yield Answer(said + "skip, fixed", lambda: fixed().skip, skipped)
    yield Answer(
        said + "npv, fixed",
        lambda: fixed().npv,
        done - skipped,
        size=max(done, skipped),
    )

    # From any age: everything up to the planned replacement after next.
    until = due + every
    late = float(rng.integers(1, 2 * round(every / step))) * step
    shut, price = float(rng.uniform(0, until)), planned * float(rng.random())
    compared = functools.cache(
        lambda: part.compare_replacement_options(
            age,
            due,
            every,
            defer_by=[late] if late < every else (),
            shuts={"shut": (shut, price)},
            discount_rate=rate,
        )
    )

    def replaced(at, price):
        before = failing(at, age)
        return before + math.exp(-rate * at) * (price + failing(until - at))

    right = {"replace": replaced(due, planned), "now": replaced(0, planned)}
    if late < every:
        right["defer"] = replaced(due + late, planned)
    right["shut"] = replaced(shut, price)
    right["skip"] = failing(until, age)
    for i, (name, cost) in enumerate(right.items()):
        yield Answer(
            f"NonRepairable.compare_replacement_options {name}",
            functools.partial(lambda i: compared().options[i].cost, i),
            cost,
        )
    yield Answer(
        "NonRepairable.compare_replacement_options best",
        lambda: compared().best.cost,
        min(right.values()),
    )


@drawn(STEPS)
def renewed_at_each_service(rng):
    """A part renewed at each service and at its failures, over a time
    ahead and in the long run."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    planned, unplanned = prices(rng)
    step, every, age, ahead = on_a_grid(rng, life, most=100)
    part = NonRepairable(
        life.model(), planned_cost=planned, unplanned_cost=unplanned
    )
    ever = life.never and math.inf or life.time_to(life.ends)
    numbered = functools.partial(replacements, unit=step / 2)
    for resets in (True, False):
        into = float(rng.integers(0, round(every / step))) * step
        first = every - (age if resets else into)
        # An end between two steps, so at no service's time.
        window = max(ahead, first) + step / 2
        if resets:
            numbers = numbered(life, window, age, 0.0, every)
            rate = eac(life, planned, unplanned, 0.0, every)
        else:
            dates = np.arange(first, window, every)
            fails = numbered(life, first, age)[0]
            whole, _ = numbered(life, every)
            fails += whole * (len(dates) - 1)
            fails += numbered(life, window - dates[-1])[0]
            numbers = fails, float(len(dates))
            rate = (planned + unplanned * whole) / every
        found = functools.cache(
            functools.partial(
                part.renewal_forecast,
                window,
                every,
                resets=resets,
                age=age,
                since_renewal=None if resets else into,
            )
        )
        cost = unplanned * numbers[0] + planned * numbers[1]
        without = numbered(life, window, age)[0]
        right = {
            "expected_failures": numbers[0],
            "expected_renewals": numbers[1],
            "expected_cost": cost,
            "failure_probability_without_renewals": fails_within(
                life, window, age
            ),
            "expected_failures_without_renewals": without,
            "cost_rate": rate,
            "run_to_failure_cost_rate": unplanned / ever,
        }
        for name, value in right.items():
            yield Answer(
                f"NonRepairable.renewal_forecast {name}, "
                f"{'resets' if resets else 'fixed'}",
                functools.partial(lambda f, a: getattr(f(), a), found, name),
                value,
            )
        yield Answer(
            "NonRepairable.renewal_forecast risk_before_service, first",
            functools.partial(lambda f: f().risk_before_service[0], found),
            fails_within(life, first, age),
        )
        if window > first + every:
            yield Answer(
                "NonRepairable.renewal_forecast risk_before_service, last",
                functools.partial(
                    lambda f: f().risk_before_service[-1], found
                ),
                float(life.failed(every)),
            )


@drawn(SUMS)
def replaced_next(rng):
    """When to replace the part in service: what each choice costs, less
    the time it serves at the part's own best cost rate, and the youngest
    age at which replacing it now is no dearer."""
    wears = bool(rng.random() < 0.7)
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_life(rng, mean, wears)
    planned, unplanned = prices(rng)
    rate = a_rate(rng)
    age = an_age(rng, life)
    part = NonRepairable(
        life.model(), planned_cost=planned, unplanned_cost=unplanned
    )
    now = planned * float(rng.uniform(0.2, 2))
    outage = life.mean * float(10 ** rng.uniform(-2, 0.7))
    price = planned * float(rng.random())
    value = min(
        least_eac(life, planned, unplanned, rate)[1],
        eac(life, planned, unplanned, rate, math.inf),
    )
    found = functools.cache(
        lambda: part.optimal_next_replacement(
            age,
            now_cost=now,
            scheduled_outages=[(outage, price)],
            policy=part.optimal_replacement_policy(discount_rate=rate),
        )
    )

    def at(until, price, age=age):
        """A choice's cost, and the size of its parts."""
        paid, served = kept(life, age, until, price, unplanned, rate)
        if math.isinf(served):
            # Nothing is discounted, and one that never fails is never
            # replaced: what a new part and those after it cost in all, up
            # to the first of those, is what this one's failure brings.
            in_all = unplanned * (1 - life.never) / life.never
            fails = paid / unplanned
            return fails * (unplanned + in_all) - in_all, unplanned + in_all
        return paid - value * served, paid + value * served

    def at_best(age=age):
        """The same of a planned replacement at its best time, which is
        now's where none later is better, and a failure's where none is."""
        times, lasting, failed, served = ahead(life, rate, age)
        paid = planned * lasting + unplanned * failed
        i = int(np.argmin(paid - value * served))
        near = times[max(i - 1, 0)], times[min(i + 1, len(times) - 1)]
        time, best = least(lambda u: at(u, planned, age)[0], *near, points=5)
        never = at(math.inf, 0.0, age)
        if min(best, never[0]) >= planned * (1 - 1e-6):
            return now, now
        return never if never[0] < best else at(time, planned, age)

    choices = {
        "outage": functools.partial(at, outage, price),
        "planned": at_best,
        "failure": functools.partial(at, math.inf, 0.0),
    }
    said = "NonRepairable.optimal_next_replacement "
    yield Answer(said + "cost_rate", lambda: found().cost_rate, value)
    costs = {name: cost() for name, cost in choices.items()}
    for i, (name, (cost, size)) in enumerate(costs.items(), 1):
        yield Answer(
            f"{said}{name}",
            functools.partial(lambda i: found().choices[i].cost, i),
            cost,
            size=size,
        )

    def at_its_time():
        time = found().choices[2].time
        if not time:
            return now
        return at(time, planned if math.isfinite(time) else 0.0)[0]

    yield Answer(
        said + "planned time",
        at_its_time,
        costs["planned"][0],
        size=costs["planned"][1],
    )
    yield Answer(
        said + "best",
        lambda: found().best.cost,
        min(now, *(cost for cost, _ in costs.values())),
        size=max(now, min(costs.values())[1]),
    )
    # (A part of any age but 0 works.)
    ages = life.mean * np.geomspace(1e-6, 4, 25)
    left = life.lasts(ages) - life.never
    ages = [float(a) for a in ages[left > 2e-3 * (1 - life.never)]]
    which = int(rng.integers(3))
    name = list(choices)[which]

    def even():
        """Now's price where the age is right: the choice costs no more
        than it at a younger age, and no less at that age."""
        youngest = found().choices[which + 1].break_even_age
        before = [choices[name](age=a)[0] for a in ages if a < youngest]
        most = max([now, *before])
        if most > now or math.isinf(youngest):
            return most
        # (An age is known to its rounding, in which a part whose failures
        # start at a rate with no bound may come to cost much more.)
        return min(now, choices[name](age=youngest * (1 + 1e-14))[0])

    yield Answer(
        f"{said}break_even_age, {name}", even, now, size=max(now, planned)
    )


#: The least chance of a count that is held to the standard by itself.
SEEN = SMALLEST


def compared(result: str, ask, right: np.ndarray, costs: tuple, budget: float):
    """A window's costs, and the chance of every number of failures and of
    planned replacements in it, against the ``right`` table of them; ``ask``
    gives the ``CostDistribution``."""
    fails, dates = np.indices(right.shape)
    amounts = costs[0] * dates + costs[1] * fails
    mean = float((right * amounts).sum())
    spread = math.sqrt(float((right * (amounts - mean) ** 2).sum()))

    def chances():
        """Its table on the right one's cells."""
        given = ask().probabilities
        found = np.zeros(right.shape)
        rows, columns = np.minimum(given.shape, right.shape)
        found[:rows, :columns] = given[:rows, :columns]
        return found

    yield Answer(result + " probabilities", chances, right)
    least = 1e-9 * costs[1]  # (the table leaves out what adds less)
    yield Answer(
        result + " mean", lambda: ask().mean, mean, size=max(mean, least)
    )
    yield Answer(
        result + " standard_deviation",
        lambda: ask().standard_deviation,
        spread,
        size=max(spread, math.sqrt(SEEN) * costs[1]),  # (of its square)
    )
    above = float(right[amounts > budget].sum())
    if above > SEEN:
        yield Answer(
            result + " probability_above",
            lambda: ask().probability_above(budget),
            above,
        )
    # A percentile is the least cost not exceeded with at least its chance.
    # Where a cost's chance comes to the level itself, either will do.
    order = np.argsort(amounts, axis=None)
    cost, by = amounts.ravel()[order], np.cumsum(right.ravel()[order])
    for i, level in enumerate((0.1, 0.5, 0.9)):
        at = [cost[np.searchsorted(by, level + d)] for d in (-1e-5, 1e-5)]

        def percentile(i=i, at=at):
            given = float(ask().percentiles[i])
            return at[0] if any(np.isclose(given, at, rtol=1e-9)) else given

        yield Answer(result + " percentiles", percentile, at[0])


def a_policy(rng, life: Life, most: int = 24) -> tuple:
    """A plan of replacements: its name, the step its times are whole
    numbers of, the age now, the arguments that ask for it, and what gives
    the right table of counts between two times."""
    step, every, age, _ = on_a_grid(rng, life)
    kind = str(rng.choice(["to failure", "age", "block", "dates"]))
    if kind == "to failure":
        return (
            kind,
            step,
            age,
            {},
            functools.partial(counted, life, age=age, unit=step),
        )
    if kind == "age":
        return (
            kind,
            step,
            age,
            {"every": every, "resets": True},
            functools.partial(counted, life, age=age, every=every, unit=step),
        )
    if kind == "block":
        since = float(rng.integers(0, round(every / step))) * step
        dates = [every - since + k * every for k in range(most + 1)]
        asked = {"every": every, "resets": False, "since_renewal": since}
    else:
        dates = some_ends(rng, step, most)
        asked = {"replace_at": dates}
    right = functools.partial(on_dates, life, dates, age=age, unit=step)
    return kind, step, age, asked, right


def some_ends(rng, step: float, most: int = 24) -> list:
    """The ends of three windows, in whole steps."""
    ends = rng.choice(np.arange(1, most + 1), 3, replace=False)
    return [float(end) * step for end in np.sort(ends)]


@drawn(STEPS)
@drawn_again
def by_window(rng):
    """What a part's maintenance costs in each of three windows and in all
    of them, and how many failures and planned replacements there are."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    costs = prices(rng)
    kind, step, age, asked, right = a_policy(rng, life)
    ends = some_ends(rng, step)
    budget = float(rng.uniform(0, 3)) * costs[1]
    part = NonRepairable(
        life.model(), planned_cost=costs[0], unplanned_cost=costs[1]
    )
    windows = functools.cache(
        lambda: part.cost_by_window(ends, age=age, **asked)
    )
    counts = functools.cache(
        lambda: part.counts_by_window(ends, age=age, **asked)
    )
    alone = functools.cache(
        lambda: part.cost_distribution(ends[-1], age=age, **asked)
    )
    for k, (start, end) in enumerate(zip([0.0, *ends], ends)):
        table = right(start, end)
        yield from compared(
            f"NonRepairable.cost_by_window {kind}",
            functools.partial(lambda k: windows().windows[k], k),
            table,
            costs,
            budget,
        )
        fails, dates = np.indices(table.shape)
        classes = (
            table[0, 0],
            table[0, 1:].sum(),
            table[1:2].sum(),
            table[2:].sum(),
        )
        yield Answer(
            "NonRepairable.cost_by_window outcome_probabilities",
            functools.partial(lambda k: windows().outcome_probabilities[k], k),
            classes,
            size=np.maximum(classes, SEEN),
        )
        for name, number in (("failures", fails), ("planned", dates)):
            expected = float((table * number).sum())
            yield Answer(
                f"NonRepairable.counts_by_window {name}",
                functools.partial(
                    lambda k, name: getattr(counts(), "expected_" + name)[k],
                    k,
                    name,
                ),
                expected,
                size=max(expected, SEEN),
            )
    yield from compared(
        f"NonRepairable.cost_distribution {kind}",
        alone,
        right(0.0, ends[-1]),
        costs,
        budget,
    )


@drawn(STEPS)
@drawn_again
def a_fleet_and_a_machine(rng):
    """The failures of a fleet of like parts of several ages in a window,
    and what several different parts cost together in one."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_life(rng, mean)
    step, every, _, _ = on_a_grid(rng, life)
    ages = [float(k) * step for k in rng.integers(0, round(every / step), 3)]
    ages = [age for age in ages if life.lasts(age) > 1e-3] or [0.0]
    units = [int(k) for k in rng.integers(1, 5, len(ages))]
    start, end = (float(k) * step for k in np.sort(rng.integers(1, 20, 2)))
    end = max(end, start + step)
    fleet = functools.cache(
        functools.partial(
            NonRepairable(life.model()).counts_by_window,
            [start, end],
            every=every,
            resets=True,
            age=ages,
            units=units,
        )
    )
    table = together(
        *(
            counted(life, start, end, age, every, step)
            for age, many in zip(ages, units)
            for _ in range(many)
        )
    )
    fails, dates = np.indices(table.shape)

    def number(chance, counts, many: int) -> np.ndarray:
        """The chance of each number from 0 up, of those it lists."""
        found = np.zeros(max(many, int(max(counts)) + 1))
        found[np.asarray(counts, int)] = chance
        return found[:many]

    for name, which, at in (
        ("failure_probabilities", "failures", fails),
        ("planned_probabilities", "planned", dates),
        ("replacement_probabilities", "replacements", fails + dates),
    ):
        right = np.bincount(at.ravel(), table.ravel())
        seen = right > SEEN

        def given(name=name, which=which, seen=seen):
            window = fleet().windows[1]
            return number(
                getattr(window, name), getattr(window, which), len(seen)
            )[seen]

        yield Answer(
            f"NonRepairable.counts_by_window fleet {name}", given, right[seen]
        )
        expected = float((table * at).sum())
        yield Answer(
            f"NonRepairable.counts_by_window fleet expected_{which}",
            functools.partial(
                lambda name: getattr(fleet().windows[1], name),
                "expected_" + which,
            ),
            expected,
            size=max(expected, SEEN),
        )

    # A machine of three parts, each on a policy of its own.
    ends = [start, end]
    asked, tables, amounts = [], [], []
    for _ in range(3):
        life = a_life(rng, mean * 10 ** rng.uniform(-0.3, 0.3), shares=False)
        life = Life(life.modes, round(life.offset / step) * step)
        costs = prices(rng)
        part = NonRepairable(
            life.model(), planned_cost=costs[0], unplanned_cost=costs[1]
        )
        asked.append(functools.partial(part.cost_by_window, ends))
        found = counted(life, start, end, unit=step)
        if rng.random() < 0.5:
            dates = [start / 2, (start + end) / 2]
            asked[-1] = functools.partial(
                part.cost_by_window, ends, replace_at=dates
            )
            found = on_dates(life, dates, start, end, unit=step / 2)
        fails, planned = np.indices(found.shape)
        tables.append(found.ravel())
        amounts.append((costs[0] * planned + costs[1] * fails).ravel())
    kept_in = [table > 1e-20 for table in tables]
    chance = functools.reduce(
        np.multiply.outer, [t[k] for t, k in zip(tables, kept_in)]
    )
    total = functools.reduce(
        np.add.outer, [a[k] for a, k in zip(amounts, kept_in)]
    )
    machine = functools.cache(
        lambda: total_cost_by_window([ask() for ask in asked])
    )
    said = "total_cost_by_window "
    mean = float((chance * total).sum())
    spread = math.sqrt(float((chance * (total - mean) ** 2).sum()))
    yield Answer(said + "mean", lambda: machine().windows[1].mean, mean)
    yield Answer(
        said + "standard_deviation",
        lambda: machine().windows[1].standard_deviation,
        spread,
        # (Of its square, as in ``compared``: a certain cost's is rounding.)
        size=max(spread, math.sqrt(SEEN) * float(total.max())),
    )
    order = np.argsort(total, axis=None)
    cost, by = total.ravel()[order], np.cumsum(chance.ravel()[order])
    for i, level in enumerate((0.1, 0.5, 0.9)):
        low, high = (
            cost[np.searchsorted(by, level + d)] for d in (-1e-5, 1e-5)
        )

        def percentile(i=i, low=low, high=high):
            """The cost, taken as right anywhere between those at a chance
            just under the level and just over it."""
            given = float(machine().windows[1].percentiles[i])
            return low + given - float(np.clip(given, low, high))

        yield Answer(said + "percentiles", percentile, low)


@drawn("closed form: so many gamma lives in a row (lives.in_a_row)")
def soon_after_a_planned_replacement(rng):
    """The failures in a window that ends a short time after so many planned
    replacements, by age, can all have come. Whichever of those they come
    between, the failures have that time together, each as if the part were
    run to failure from new. (The part in now is new or, older than that
    time, goes at its planned replacement.)"""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_gamma_life(rng, mean)
    alive = working(life)
    every = mean * 10 ** rng.uniform(-2, 0)
    left = every * 10 ** rng.uniform(-4, -0.5)
    planned = int(rng.integers(1, 14))
    age = 0.0 if rng.random() < 0.4 else float(rng.uniform(left, every))
    if alive.lasts(age) < 1e-3:
        age = 0.0
    fails = in_a_row(alive, left)
    orders = [math.comb(i + planned - (age > 0), i) for i in range(len(fails))]
    right = np.zeros((len(fails), planned + 1))
    right[:, planned] = orders * fails / alive.lasts(age)
    right[:, planned] *= alive.lasts(every) ** planned
    if life.dead:
        right = with_the_dead(right, life.dead, age == 0)

    part = NonRepairable(life.model(), planned_cost=1.0, unplanned_cost=10.0)
    end = planned * every - age + left

    def chances():
        """Its chances, on the right ones' cells."""
        given = part.cost_distribution(end, every, resets=True, age=age)
        found = np.zeros(right.shape)
        rows, columns = np.minimum(given.probabilities.shape, right.shape)
        found[:rows, :columns] = given.probabilities[:rows, :columns]
        return found[:, planned]

    yield Answer(
        "NonRepairable.cost_distribution probabilities",
        chances,
        right[:, planned],
    )


def some_dead(rng, life: Life) -> Life:
    """The ``life``, one in four with a share of parts dead on arrival (of
    one mode: surpyval's mixtures have none)."""
    if len(life.modes) > 1 or rng.random() < 0.75:
        return life
    return Life(
        life.modes,
        life.offset,
        few_digits(within(rng, "share dead on arrival")),
    )


@drawn("a chain over where in the shuts' cycle each part is put in")
@drawn_again
def at_shuts(rng):
    """Replacing a part at shuts, cheaply, or on any day: what a rule costs
    in the long run."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2), shares=False)
    unplanned = prices(rng)[1]
    price, turnaround, dearer = np.sort(
        unplanned * 10 ** rng.uniform(-3, 0, 3)
    )
    rate = a_rate(rng)
    # Everything falls on an eighth of the time between shuts.
    step = life.mean * within(rng, EVERY) / 8
    if life.offset:
        step = life.offset / max(1, round(life.offset / step))
    period = 8 * step
    many = int(rng.integers(2, 4))  # a turnaround every so many shuts
    # The ages a rule replaces from fall between those a part can have at a
    # shut, so that none is at its limit.
    ages = {
        "shut": (float(rng.integers(0, 24)) + 0.5) * step,
        "turnaround": (float(rng.integers(0, 24)) + 0.5) * step,
        "anytime": float(rng.integers(8, 40)) * step,
    }
    also = str(rng.choice(["", "turnaround", "anytime"]))
    kinds = ["shut", also] if also else ["shut"]
    cycle = many if also == "turnaround" else 1
    times = [(k * period, ages["shut"], price) for k in range(cycle)]
    costs, days = {"shut": price}, [Opportunity("shut", period=period)]
    if also == "turnaround":
        times.append((4 * step, ages[also], turnaround))
        costs[also] = turnaround
        days.append(Opportunity(also, period=many * period, offset=4 * step))
    any_day = (ages[also], dearer) if also == "anytime" else None
    life = some_dead(rng, life)
    part = NonRepairable(
        life.model(),
        planned_cost=dearer,
        unplanned_cost=unplanned,
        opportunity_costs=costs,
    )

    def work(n):
        return on_shuts(
            life, cycle * period, times, unplanned, rate, any_day, n
        )

    yield Answer(
        f"NonRepairable.opportunity_policy_cost {' '.join(kinds)}",
        lambda: part.opportunity_policy_cost(
            Opportunities(days, any_day=any_day is not None),
            {kind: ages[kind] for kind in kinds},
            discount_rate=rate,
        ),
        float(halved(work, 16 * cycle, agree=1e-4, most=5)),
    )


#: How many days apart each kind of stop may be: no two fall together but
#: at the multiples of both.
PRIMES = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37]


def on_many_stops(life: Life, stops, unplanned: float, begin: int, end: int):
    """What a rule over stops costs a day from the day ``begin`` to ``end``,
    from a part put in at a day before 0, each as likely: at each multiple of a
    stop's ``every`` days a part at least its ``age`` old (a hair less than a
    whole number) is replaced for its ``price`` (``stops`` of ``(every, age,
    price)``; of two on a day, by the one that takes the younger parts), and a
    failure at once for ``unplanned``.

    How many parts were put in at each day, and through the day before it, are
    followed a day at a time, those of a day as if put in at its middle, and
    fail by the life."""
    # No part gets to be older than this: its stop has come. (Of those in at
    # 0, none is more than half as old.)
    oldest = 2 * min(int(age) + every + 2 for every, age, _ in stops)
    ages = np.arange(2 * oldest) / 2
    # Of those put in so long before a day begins, the oldest first.
    fails = np.diff(life.failed(np.stack([ages, ages + 1])), axis=0)[0][::-1]
    lasts = life.lasts(ages)[::-1]
    still = float(life.lasts(0.5))
    put_in = np.zeros(2 * (oldest + end))
    # (In as many places, as a rule may keep parts' dates as far apart.)
    put_in[oldest + 1 : 2 * oldest : 2] = 2 / oldest / lasts[oldest + 1 :: 2]
    spent = 0.0
    for day in range(end):
        # Those in place as the day begins, its stops over.
        here = put_in[2 * day : 2 * (day + oldest)]
        failed = float(here @ fails)
        # (One put in may fail in what is left of the day, and the next, so
        # that as many are left in place as failed.)
        failed /= still
        put_in[2 * (day + oldest)] = failed
        cost = unplanned * failed
        due = [
            (age, price)
            for every, age, price in stops
            if (day + 1) % every == 0
        ]
        if due:
            age, price = min(due)
            here = put_in[2 * (day + 1) : 2 * (day + 1 + oldest)]
            old = slice(0, max(2 * oldest - math.ceil(2 * age), 0))
            replaced = float(here[old] @ lasts[old])
            here[old] = 0.0
            put_in[2 * (day + 1 + oldest) - 1] = replaced
            cost += price * replaced
        if day >= begin:
            spent += cost
    return spent / (end - begin)


@drawn("a chain over the day that each part is put in")
def at_stops_that_seldom_fall_together(rng):
    """Replacing a part at stops of four kinds, each every so many days, which
    all fall on one day again only after tens of thousands of others: what a
    rule costs in the long run, over a whole such cycle."""
    life = a_life(rng, float(rng.uniform(300, 900)), wears=True, shares=False)
    life, stops, many = Life(life.modes), [], 0
    while not 22_000 < many < 60_000:
        every = rng.choice(PRIMES, 4, replace=False)
        cycle = math.prod(map(int, every))
        many = sum(cycle // int(each) for each in every)
        if cycle > 200_000:
            many = 0
    unplanned = prices(rng)[1]
    costs = {}
    for each in map(int, every):
        price = float(unplanned * 10 ** rng.uniform(-2, -0.1))
        age = round(life.mean * rng.uniform(0.1, 1.2)) - 2.0**-10
        costs[f"every {each}"] = price
        stops.append((each, age, price))
    part = NonRepairable(
        life.model(),
        planned_cost=0.95 * unplanned,
        unplanned_cost=unplanned,
        opportunity_costs=costs,
    )
    days = [Opportunity(f"every {n}", period=float(n)) for n, _, _ in stops]
    begin = round(15 * life.mean)
    yield Answer(
        "NonRepairable.opportunity_policy_cost over a long cycle",
        lambda: part.opportunity_policy_cost(
            Opportunities(days, any_day=False),
            {f"every {n}": age for n, age, _ in stops},
        ),
        on_many_stops(life, stops, unplanned, begin, begin + 3 * cycle),
    )


@drawn("a chain over where in the shuts' cycle each part is put in")
@drawn_again
def best_age_at_shuts(rng):
    """The age to replace a part from at a shut, where shuts are all there
    is, and what that costs."""
    # (Of one mode, so that the parts replaced are all those past an age.)
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_life(rng, mean, wears=True, shares=False)
    life = Life(((1.0, *life.modes[-1][1:]),), life.offset)
    period = life.mean * within(rng, EVERY)
    if life.offset:
        period = 8 * life.offset / max(1, round(8 * life.offset / period))
    unplanned = prices(rng)[1]
    price, dearer = np.sort(unplanned * 10 ** rng.uniform(-3, 0, 2))
    rate = a_rate(rng)
    life = some_dead(rng, life)
    part = NonRepairable(
        life.model(),
        planned_cost=dearer,
        unplanned_cost=unplanned,
        opportunity_costs={"shut": price},
    )
    shuts = Opportunities([Opportunity("shut", period=period)], any_day=False)
    policy = functools.cache(
        lambda: part.optimal_opportunity_policy(shuts, discount_rate=rate)
    )
    # Tried at the edges of the cells a period is cut in.
    n = 32

    def cost(cells, finer=1):
        times = [(0.0, cells * period / n, price)]
        return on_shuts(life, period, times, unplanned, rate, None, n * finer)

    last = max(2 * n, round(6 * life.mean / period * n))
    tried = np.unique(np.linspace(0, last, 40).astype(int))
    found = [cost(int(cells)) for cells in tried]
    i = int(np.argmin(found))
    near = np.linspace(tried[max(i - 1, 0)], tried[min(i + 1, 39)], 33)
    near = np.unique(near.round()).astype(int)
    best = near[int(np.argmin([cost(int(cells)) for cells in near]))]
    # Between those too, and the best few, each worked out until it settles.
    apart = np.diff(near).max(initial=1)
    fine = max(1, math.ceil(8 / apart))  # (No finer cells than that takes.)
    nearer = best + np.round(apart * np.arange(-8, 9) / 8 * fine) / fine
    nearer = np.unique(np.maximum(nearer, 1 / fine))  # (An age over 0.)
    j = int(np.argmin([cost(cells, fine) for cells in nearer]))
    few = nearer[max(j - 1, 0) : j + 2]
    found = halved(lambda finer: [cost(c, finer) for c in few], fine, 1e-5)
    yield Answer(
        "NonRepairable.optimal_opportunity_policy "
        + ("eac" if rate else "cost_rate"),
        lambda: policy().eac if rate else policy().cost_rate,
        min(*found, eac(life, 0.0, unplanned, rate, math.inf)),
    )


@drawn("the mean life and the mean replacement, by their closed forms")
def run_until_it_fails(rng):
    """A part run to failure, each replacement taking its time: how often
    it fails and how much of the time it works."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    down = life.mean * float(10 ** rng.uniform(-5, 0))
    if rng.random() < 0.25:
        time = surv.ExactEventTime.from_params(down)
    else:
        repair = a_life(rng, down, shares=False)
        time, down = repair.model(), repair.mean
    unplanned = prices(rng)[1]
    part = NonRepairable(life.model(), time, unplanned_cost=unplanned)
    up = (1 - life.dead) * life.mean
    # Where some units never fail, sooner or later one of them is in.
    often = 0.0 if life.never else 1 / (up + down)
    right = {
        "failure_frequency": often,
        "mean_unavailability": often * down,
        "mean_availability": 1.0 if life.never else up / (up + down),
    }
    for name, value in right.items():
        yield Answer(f"NonRepairable.{name}", getattr(part, name), value)
    yield from fields(
        "run_to_failure",
        lambda: run_to_failure(part),
        {
            "failure_rate": often,
            "availability": right["mean_availability"],
            "cost_rate": often * unplanned,
            "mean_replacement_time": down,
            "mean_life": math.inf if life.never else up,
        },
    )


@drawn(SUMS)
def on_a_schedule(rng):
    """A part replaced at an age, against running it to failure, and the
    longest age that keeps its failures within a limit."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    planned, unplanned = prices(rng)
    part = NonRepairable(
        life.model(), planned_cost=planned, unplanned_cost=unplanned
    )
    interval = life.mean * float(10 ** rng.uniform(-2, 1))
    mean = life.time_to(interval)
    ever = eac(life, planned, unplanned, 0.0, math.inf)
    now = eac(life, planned, unplanned, 0.0, interval)
    said = "scheduled_replacement"
    yield from fields(
        said,
        lambda: scheduled_replacement(part, interval),
        {
            "failure_probability": float(life.failed(interval)),
            "mean_cycle": mean,
            "failure_rate": float(life.failed(interval)) / mean,
            "replacement_rate": float(life.lasts(interval)) / mean,
            "cost_rate": now,
            "run_to_failure_cost_rate": ever,
            "saving_rate": ever - now,
        },
        saving_rate=max(ever, now),
    )
    chance = float(life.failed(interval))
    if max(life.dead, 1e-9) < chance < (1 - life.never) * (1 - 1e-9):
        yield Answer(
            said + " target_failure_probability",
            lambda: float(
                life.failed(
                    scheduled_replacement(
                        part, target_failure_probability=chance
                    ).interval
                )
            ),
            chance,
        )
    # A limit on the failures an hour, met at this age and past no later
    # one: below what running to failure has (none, if some never fail).
    if life.never:
        return
    ages, _, failed, served = ahead(life, 0.0)
    rates = failed / served
    limit = float(life.failed(interval)) / mean
    if 0 < limit < 0.999 * rates[-1]:

        def longest():
            """The rate at its age, or the least of any later age."""
            age = scheduled_replacement(part, target_failure_rate=limit)
            age = age.interval
            found = float(life.failed(age)) / life.time_to(age)
            later = rates[ages > age].min(initial=math.inf)
            return found if later > (1 - 1e-6) * limit else later

        yield Answer(said + " target_failure_rate", longest, limit)


def tests_to_find(life: Life, runs: float) -> float:
    """The mean number of tests from when a unit is put in to the one that
    finds it failed, ``runs`` of its age apart: a sum over the tests, and
    past ten thousand of them the integral they are the midpoints of."""
    tests = np.arange(1, 10_001)
    left = life.lasts((tests[-1] + 0.5) * runs)
    found = 1.0 + float(life.lasts(tests * runs).sum())
    if left > 1e-15:
        found += (
            life.time_to(life.ends) - life.time_to((tests[-1] + 0.5) * runs)
        ) / runs
    return found


def hidden(life: Life, every: float, off: float, renewed: bool) -> tuple:
    """The long run of a unit whose failures only a test finds, each test
    taking it ``off`` line: how often one is found failed, how long it had
    been, and the share of the time it cannot act."""
    runs = every - off
    if renewed:
        failed = integral(life.failed, 0, runs, life.offset)
        found = float(life.failed(runs))
        unseen = failed / found if found else math.nan
        return found / every, unseen, (failed + off) / every
    tests = tests_to_find(life, runs)
    up = (1 - life.dead) * life.mean
    return 1 / (tests * every), tests * runs - up, 1 - up / (tests * every)


@drawn("the renewal at each failure found, a sum over the tests")
def hidden_until_a_test(rng):
    """A protective device whose failures only a test finds: how often it
    is found failed, what that costs, and the interval between tests."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_life(rng, mean)
    renewed = bool(rng.random() < 0.4)
    if not renewed:
        life = Life(life.modes, life.offset, life.dead)
    every = life.mean * float(10 ** rng.uniform(-2, 1))
    off = every * float(10 ** rng.uniform(-5, -0.5) * (rng.random() < 0.5))
    test, repair, harm = 10 ** rng.uniform(0, 6, 3)
    demands = float(10 ** rng.uniform(-3, 1)) / life.mean
    device = NonRepairable(life.model())
    how = {
        "test_cost": test,
        "repair_cost": repair,
        "demand_rate": demands,
        "consequence_cost": harm,
        "renewed_at_test": renewed,
    }

    def cost(every, off=off):
        found, _, down = hidden(life, every, off, renewed)
        return test / every + repair * found + harm * demands * down

    found, waited, down = hidden(life, every, off, renewed)
    right = {
        "failures_found_rate": found,
        "mean_unavailability": down,
        "multiple_failure_rate": demands * down,
        "cost_rate": cost(every),
    }
    if found:
        right["mean_time_to_find"] = waited
    yield from fields(
        "failure_finding",
        lambda: failure_finding(device, every, test_duration=off, **how),
        right,
    )
    # The longest interval within a limit: the one the limit was made at.
    least_down = hidden(life, 1e-3 * life.mean, 0.0, renewed)[2]
    limit = hidden(life, every, 0.0, renewed)[2]
    said = "optimal_failure_finding_interval "
    if not life.never and limit > 1.01 * least_down:
        yield Answer(
            said + "target",
            lambda: hidden(
                life,
                optimal_failure_finding_interval(
                    device,
                    target_unavailability=limit,
                    renewed_at_test=renewed,
                ).interval,
                0.0,
                renewed,
            )[2],
            limit,
        )
    # The cheapest, tried over all intervals, the age before which it cannot
    # fail, and leaving it failed.
    _, best = least(
        lambda t: cost(t, 0.0), 1e-4 * life.mean, 1e3 * life.mean, points=71
    )
    best = min(best, harm * demands * (1 - life.never))
    if life.offset:
        best = min(best, cost(life.offset, 0.0))

    def chosen():
        every = optimal_failure_finding_interval(device, **how).interval
        if math.isinf(every):
            return harm * demands * (1 - life.never)
        return cost(every, 0.0)

    yield Answer(said + "cost", chosen, best)


@drawn("a fine grid, a step at a time, halved until it settles")
def hidden_over_a_window(rng):
    """A protective device tested on given days, whose failures a demand
    may show too: what each test finds, and what a window costs. (A test
    as the window ends is the next window's.)"""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    step, _, age, until = on_a_grid(rng, life, 25)
    whole = round(until / step)
    points = np.arange(1, whole + 1)
    many = min(int(rng.integers(0, 8)), whole)
    days = np.sort(rng.choice(points, many, replace=False))
    tests = days * step
    demands = float(10 ** rng.uniform(-2, 1)) / life.mean
    shows = bool(rng.random() < 0.5)
    rate = a_rate(rng)
    test, repair, harm = 10 ** rng.uniform(0, 6, 3)

    def work(steps):
        n = whole * steps
        before, after = unseen(life, tests, until, demands * shows, age, n)
        now = np.linspace(0, until, n + 1)
        down = [
            until / n / 2 * (then[:-1] @ after[:-1] + then[1:] @ before[1:])
            for then in (np.ones(n + 1), np.exp(-rate * now))
        ]
        return np.r_[before[points * steps], down]

    *chances, down, worth = halved(work, 8, agree=1e-5, small=1e-9)
    done = days[days < whole]
    many = len(done)
    found = np.array(chances)[done - 1]
    each = harm + repair * shows  # what a demand it meets failed costs
    then = np.exp(-rate * step * done)
    device = NonRepairable(life.model())
    right = {
        "failures_found": found.sum(),
        "failed_time": down,
        "mean_unavailability": down / until,
        "demands_on_failed": demands * down,
        "tests_cost": test * many,
        "repairs_cost": repair * (found.sum() + shows * demands * down),
        "consequence_cost": harm * demands * down,
        "cost": test * many + repair * found.sum() + each * demands * down,
        "present_value": then @ (test + repair * found)
        + each * demands * worth,
        "unavailability": np.r_[0.0, chances],
    }
    if many:
        right["found_at_tests"] = found
    yield from fields(
        "failure_finding_window",
        lambda: failure_finding_window(
            device,
            tests,
            whole * step,
            age=age,
            test_cost=test,
            repair_cost=repair,
            demand_rate=demands,
            consequence_cost=harm,
            discount_rate=rate,
            demands_reveal=shows,
            times=np.r_[0.0, points] * step,
        ),
        right,
        found_at_tests=np.maximum(found, SEEN),
        unavailability=np.maximum(np.r_[0.0, chances], SEEN),
    )


def seen_in_time(warning: Life, every: float, finds: float) -> float:
    """The chance that a warning of failure is found before the failure,
    by inspections ``every`` so long that each find it with the chance
    ``finds``: the first after it comes at random within ``every``, and the
    ``j``-th finds it if the warning lasts until then and none before did."""
    most = 1 if finds == 1 else math.ceil(-30 / math.log1p(-finds))
    most = min(most, math.ceil(warning.ends / every))
    ends = np.r_[
        edges(0, every, warning.offset),
        np.arange(4 * most + 1) * every / 4,
        min(warning.offset, most * every),
    ]
    ends = np.unique(ends)
    lasting = summed(warning.lasts, ends) / every
    nth = (ends[1:] + ends[:-1]) // (2 * every)
    return float(finds * (1 - finds) ** nth @ lasting)


@drawn("each inspection's chance to be the one that finds the warning")
def warned_of_failure(rng):
    """Inspecting for a warning of failure: how many are found in time,
    what is left and what it costs, and the best time between
    inspections."""
    warning = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2), shares=False)
    # (Of one kind: two are ``warned_of_two_kinds_of_failure``.)
    warning = Life(((1.0, *warning.modes[-1][1:]),), warning.offset)
    interval = warning.model()
    if rng.random() < 0.3:
        # A warning always as long.
        warning = Life(((1.0, "weibull", 1e-12, 1.0),), warning.mean)
        interval = warning.offset
    finds = 1.0 if rng.random() < 0.3 else float(rng.uniform(0.5, 1.0))
    every = warning.mean * within(rng, EVERY)
    onsets = float(10 ** rng.uniform(-3, 0)) / warning.mean
    harm = float(10 ** rng.uniform(0, 6))
    look, act = harm * 10 ** rng.uniform(-4, 0, 2)
    how = {
        "onset_rate": onsets,
        "detection_probability": finds,
        "inspection_cost": look,
        "found_cost": act,
        "failure_cost": harm,
    }

    def cost(every):
        seen = seen_in_time(warning, every, finds)
        return look / every + onsets * (act * seen + harm * (1 - seen))

    seen = seen_in_time(warning, every, finds)
    yield from fields(
        "on_condition",
        lambda: on_condition(interval, every, **how),
        {
            "detection_probability": seen,
            "failure_rate": onsets * (1 - seen),
            "found_rate": onsets * seen,
            "inspection_rate": 1 / every,
            "cost_rate": cost(every),
        },
        failure_rate=onsets * max(1 - seen, 1e-9),
    )
    said = "optimal_on_condition_interval "
    # (Any shorter, the inspections alone cost more than none being made.)
    never = onsets * harm
    low = min(0.03 * warning.mean, look / never)
    _, found = least(cost, low, 1e3 * warning.mean, points=150)

    def chosen():
        best = optimal_on_condition_interval(interval, **how).interval
        return cost(best) if math.isfinite(best) else never

    yield Answer(said + "cost", chosen, min(found, never))
    limit = onsets * (1 - seen)
    if 1e-6 * onsets < limit:
        # The chance of a miss rises with the interval.
        yield Answer(
            said + "target",
            lambda: onsets
            * (
                1
                - seen_in_time(
                    warning,
                    optimal_on_condition_interval(
                        interval,
                        onset_rate=onsets,
                        detection_probability=finds,
                        target_failure_rate=limit,
                    ).interval,
                    finds,
                )
            ),
            limit,
        )


@drawn("the chance that the next inspection comes in the warning")
@drawn_again
def warned_of_two_kinds_of_failure(rng):
    """The best time between inspections for a warning that is of one kind or
    another, one of them longer."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    warning = a_life(rng, mean, shares=False)
    while len(warning.modes) < 2:
        warning = a_life(rng, mean, shares=False)
    onsets = float(10 ** rng.uniform(-3, 0)) / warning.mean
    harm = float(10 ** rng.uniform(0, 6))
    look, act = harm * 10 ** rng.uniform(-4, 0, 2)
    finds = 1.0 if rng.random() < 0.3 else float(rng.uniform(0.5, 1.0))

    def cost(every):
        seen = seen_in_time(warning, every, finds)
        return look / every + onsets * (act * seen + harm * (1 - seen))

    never = onsets * harm
    low = min(0.03 * warning.mean, look / never)
    _, found = least(cost, low, 1e3 * warning.mean, points=150)

    def chosen():
        best = optimal_on_condition_interval(
            warning.model(),
            onset_rate=onsets,
            detection_probability=finds,
            inspection_cost=look,
            found_cost=act,
            failure_cost=harm,
        ).interval
        return cost(best) if math.isfinite(best) else never

    yield Answer(
        "optimal_on_condition_interval cost, two kinds",
        chosen,
        min(found, never),
    )


@drawn(STEPS)
@drawn_again
def visits_in_layers(rng):
    """Visits that renew one part each time and a deeper one every so many
    times: what they cost, and the best time between them and depth."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    parts = [a_life(rng, mean), a_life(rng, mean * 10 ** rng.uniform(0, 1.3))]
    costs = [prices(rng), prices(rng)]
    visit = costs[0][1] * float(10 ** rng.uniform(-4, 0))
    interval = mean * within(rng, EVERY)
    ratio, most = int(rng.integers(1, 13)), int(rng.integers(1, 7))
    light, deep = (
        NonRepairable(life.model(), planned_cost=c, unplanned_cost=u)
        for life, (c, u) in zip(parts, costs)
    )
    if rng.random() < 0.2:
        light, parts, costs = None, parts[1:], costs[1:]
    layers = [ratio] if light is None else [1, ratio]

    def cost(interval, layers):
        """A visit's cost, and each part's planned replacement and failures
        since its last, over the time between them."""
        found = visit / interval
        for life, (planned, unplanned), k in zip(parts, costs, layers):
            fails = replacements(life, k * interval)[0]
            found += (planned + unplanned * fails) / (k * interval)
        return found

    yield Answer(
        "layered_cost_rate",
        lambda: layered_cost_rate(
            light, deep, interval, ratio, visit_cost=visit
        ),
        cost(interval, layers),
    )
    # The best of a run of times between visits with each depth, on grids of
    # shorter and shorter steps, then worked out in full.
    longest = 4 * max(life.mean for life in parts)
    tried = []
    for until in (longest, longest / 10, longest / 100):
        n = 1500
        now = np.arange(1, n + 1) * until / n
        by = []
        for life, (planned, unplanned) in zip(parts, costs):
            dead = life.dead
            alive = Life(life.modes, life.offset, 0.0, life.never / (1 - dead))
            count = Replaced(alive, until, n).failures()[1:]
            count = (count + dead) / (1 - dead)
            by.append((planned + unplanned * count) / now)
        for k in range(1, most + 1 if light is not None else 2):
            many = n // k
            found = visit / now[:many] + by[-1][k * np.arange(1, many + 1) - 1]
            if light is not None:
                found = found + by[0][:many]
            i = int(np.argmin(found))
            tried.append((found[i], now[i], k, until / n))
    layers = [1, 1] if light is not None else [1]
    best = math.inf
    for _, near, k, step in sorted(tried)[:3]:
        depths = [*layers[:-1], k]
        best = min(
            best,
            least(
                lambda interval, depths=depths: cost(interval, depths),
                max(near - step, near / 2),
                near + step,
                points=3,
                thirds=6,
            )[1],
        )
    never = sum(
        0.0 if life.never else u / ((1 - life.dead) * life.mean)
        for life, (_, u) in zip(parts, costs)
    )

    def chosen():
        plan = optimal_layered_visits(
            light, deep, visit_cost=visit, max_ratio=most
        )
        if math.isinf(plan.interval):
            return never
        return cost(plan.interval, [*layers[:-1], plan.ratio])

    yield Answer("optimal_layered_visits", chosen, min(best, never))


def grown(power: float, kept: float, cycles: int) -> float:
    """The failures in ``cycles`` periods between overhauls that each leave
    a share ``kept`` of the age, in those of a period from new: ages are in
    periods, and the failures by one go as its ``power``."""
    age = failures = 0.0
    for _ in range(cycles):
        failures += (age + 1) ** power - age**power
        age = kept * (age + 1)
    return failures


@drawn("the power law's closed forms")
def mended_as_it_was(rng):
    """A unit mended at each failure and as old as it was: when to overhaul
    or replace it, by time or by the count of its failures."""
    scale = float(1000 * 10 ** rng.uniform(-1, 2))
    power = float(rng.uniform(1.05, 6))
    mend = float(10 ** rng.uniform(0, 5))
    overhaul = mend * float(10 ** rng.uniform(0.05, 4))
    new = overhaul * float(10 ** rng.uniform(0, 2))
    kept = float(rng.uniform(0, 0.95))
    unit = Repairable(CrowAMSAA.from_params([scale, power]))
    unit.set_repair_and_overhaul_costs(cr=mend, co=overhaul)
    t = scale * float(10 ** rng.uniform(-1, 1))
    failures = (t / scale) ** power
    said = "Repairable."
    yield Answer(
        said + "cost", lambda: unit.cost(t), mend * failures + overhaul
    )
    yield Answer(
        said + "cost_rate",
        lambda: unit.cost_rate(t),
        (mend * failures + overhaul) / t,
    )

    def cheapest(fixed, periods=1, failing=1.0) -> float:
        """The least rate of a cycle of ``periods`` that costs ``fixed``
        and ``failing`` times the failures of a period from new."""
        every = fixed / (mend * failing * (power - 1))
        every = scale * every ** (1 / power)
        found = mend * failing * (every / scale) ** power + fixed
        return found / (periods * every)

    def by_time():
        every = unit.find_optimal_overhaul_interval()
        return (mend * (every / scale) ** power + overhaul) / every

    yield Answer(
        said + "find_optimal_overhaul_interval", by_time, cheapest(overhaul)
    )
    yield Answer(
        said + "optimal_overhaul_policy",
        lambda: unit.optimal_overhaul_policy().cost_rate,
        cheapest(overhaul),
    )
    counts = np.arange(1, 31)
    times = scale * np.exp(
        special.gammaln(counts + 1 / power) - special.gammaln(counts)
    )
    n = int(rng.integers(1, 31))
    yield Answer(
        said + "expected_time_to_nth_failure",
        lambda: unit.expected_time_to_nth_failure(n),
        times[n - 1],
    )
    yield Answer(
        "minimal_repair_time_to_nth_failure",
        lambda: minimal_repair_time_to_nth_failure(scale, power, n),
        times[n - 1],
    )
    yield Answer(
        said + "optimal_failure_limit_policy",
        lambda: unit.optimal_failure_limit_policy().cost_rate,
        ((mend * (counts - 1) + overhaul) / times).min(),
    )
    cycles = int(rng.integers(1, 9))
    paid = mend * failures * grown(power, kept, cycles)
    yield Answer(
        said + "overhaul_replace_cost_rate",
        lambda: unit.overhaul_replace_cost_rate(t, cycles, kept, new),
        (paid + (cycles - 1) * overhaul + new) / (cycles * t),
    )
    settled = kept / (1 - kept)
    plans = {
        "replace only": cheapest(new),
        "overhaul only": cheapest(
            overhaul, failing=(settled + 1) ** power - settled**power
        ),
        "failure limit": ((mend * (counts - 1) + new) / times).min(),
        "overhaul and replace": min(
            cheapest((k - 1) * overhaul + new, k, grown(power, kept, k))
            for k in range(2, 21)
        ),
    }
    policy = functools.cache(
        lambda: unit.optimal_overhaul_replace_policy(kept, new)
    )
    yield Answer(
        said + "optimal_overhaul_replace_policy",
        lambda: policy().cost_rate,
        min(plans.values()),
    )
    for plan, right in plans.items():
        yield Answer(
            said + "optimal_overhaul_replace_policy " + plan,
            functools.partial(
                lambda plan: policy().alternatives[plan]["cost_rate"], plan
            ),
            right,
        )


@drawn("the chance of fewer than n failures by each time, summed")
def failing_ever_faster(rng):
    """A unit mended as it was whose failures come faster by the same share
    each year (Cox and Lewis's process)."""
    start = float(10 ** rng.uniform(-5, -2))
    faster = start * float(10 ** rng.uniform(-1.5, 1.5))
    mend = float(10 ** rng.uniform(0, 5))
    overhaul = mend * float(10 ** rng.uniform(0.05, 3))
    unit = Repairable(CoxLewis.from_params([math.log(start), faster]))
    unit.set_repair_and_overhaul_costs(cr=mend, co=overhaul)

    def failures(t):
        return start * np.expm1(faster * np.asarray(t)) / faster

    def rate(t):
        return float((mend * failures(t) + overhaul) / t)

    t = float(10 ** rng.uniform(-1, 0.7)) / faster
    yield Answer("Repairable.cost_rate", lambda: unit.cost_rate(t), rate(t))
    _, right = least(rate, 1e-4 / faster, 60 / faster, points=200)
    yield Answer(
        "Repairable.optimal_overhaul_policy",
        lambda: rate(unit.optimal_overhaul_policy().interval),
        right,
    )
    # By then 200 failures are expected, and fewer than 30 next to never.
    until = math.log1p(200 * faster / start) / faster
    times = [
        integral(lambda t: special.gammaincc(n, failures(t)), 0, until)
        for n in range(1, 31)
    ]
    n = int(rng.integers(1, 31))
    yield Answer(
        "Repairable.expected_time_to_nth_failure",
        lambda: unit.expected_time_to_nth_failure(n),
        times[n - 1],
    )
    by_count = [(mend * k + overhaul) / time for k, time in enumerate(times)]
    yield Answer(
        "Repairable.optimal_failure_limit_policy",
        lambda: unit.optimal_failure_limit_policy().cost_rate,
        min(by_count),
    )
    yield Answer(
        "Repairable.find_optimal_replacement_failure_count",
        lambda: by_count[unit.find_optimal_replacement_failure_count() - 1],
        min(by_count),
    )


@drawn("quadrature over the frailties and over the time ahead")
def mended_or_replaced(rng):
    """A fleet of units that differ in how often they fail: keep mending
    one, or replace it at an age or a count of failures; and for one unit,
    whether to replace it now."""
    often = float(1000 * 10 ** rng.uniform(-1, 1))
    wears, ties = float(rng.uniform(1, 5)), float(rng.uniform(0, 2))
    mend, replace = 10 ** rng.uniform(0, 5), 10 ** rng.uniform(1, 6)
    fail = replace * float(10 ** rng.uniform(-3, 0.5))
    ended = (replace + fail) * float(rng.choice([1.0, rng.uniform(0.5, 3)]))
    rate = a_rate(rng)
    fleet = Fleet(
        often,
        float(rng.uniform(0.8, 3)),
        often * float(10 ** rng.uniform(-0.3, 1)),
        wears,
        float(10 ** rng.uniform(-1.3, 0.3)),
        ties,
        mend + fail,
        ended,
        rate,
    )
    # No further apart than times to a write-off within the range.
    while fleet.spread > RANGE["spread of a life"][1]:
        fleet = dataclasses.replace(fleet, varies=fleet.varies / 2)
    plan = RepairOrReplace(
        JointFrailty.from_params(
            (fleet.often, fleet.faster),
            (fleet.lasts, wears),
            fleet.varies,
            ties,
        ),
        repair_cost=mend,
        replacement_cost=replace,
        failure_cost=fail,
        write_off_cost=ended,
        discount_rate=rate,
    )

    def by_age(units, age, until):
        cost, time = fleet.kept(units, age, until, replace)
        return cost / time

    cost, time = fleet.kept(fleet.units, 0.0)
    keep = cost / time
    counts = min(
        cost / time
        for cost, time in fleet.counted(fleet.units, 0.0, fail + replace)
    )
    # (Where mending costs far more than replacing, the best age is a small
    # part of the time between failures.)
    aged = least(
        lambda until: by_age(fleet.units, 0.0, until),
        1e-4 * min(often, fleet.lasts),
        20 * fleet.lasts,
        points=80,
        thirds=20,
    )[1]
    best = min(keep, counts, aged)
    yield from fields(
        "RepairOrReplace.fleet_policy",
        plan.fleet_policy,
        {
            "keep_repairing_cost_rate": keep,
            "age_cost_rate": min(aged, keep),
            "failure_count_cost_rate": counts,
            "cost_rate": best,
        },
    )
    # One unit of the fleet, at its age.
    u = float(10 ** rng.uniform(-0.7, 0.7))
    age = min(often, fleet.lasts) * float(10 ** rng.uniform(-1, 0.3))
    just = bool(rng.random() < 0.5)
    # (To well past any write-off, for a unit however young.)
    furthest = max(30.0, 10 * u ** (-ties / wears) * fleet.lasts / age)
    ahead = age * (1 + np.geomspace(1e-3, furthest, 80))

    def savings(u) -> dict:
        """What each way to keep it saves on replacing it now."""
        one = np.array([u]), np.ones(1)

        def saved(cost_time):
            cost, time = cost_time
            return replace - mend * just + best * time - cost

        later = [saved(fleet.kept(one, age, t, replace)) for t in ahead]
        i = int(np.argmax(later))
        low, high = ahead[max(i - 1, 0)], ahead[min(i + 1, 79)]
        later += [
            saved(fleet.kept(one, age, t, replace))
            for t in np.linspace(low, high, 20)
        ]
        kept = saved(fleet.kept(one, age))
        return {
            "keep_saving": kept,
            "age_saving": max(kept, *later),
            "failure_count_saving": max(
                saved(x) for x in fleet.counted(one, age, fail + replace)
            ),
        }

    right = savings(u)
    right["saving"] = max(0.0, *right.values())
    cost, time = fleet.kept((np.array([u]), np.ones(1)), age)
    size = replace + cost + best * time
    if right["age_saving"] < 1e-3 * size - mend * just:
        # The best age is now, or all but now.
        del right["age_saving"]
    decision = functools.cache(
        lambda: plan.unit_decision(age, frailty=u, just_failed=just)
    )
    fails = u * fleet.faster * (age / often) ** fleet.faster / age
    ends = u**ties * wears * (age / fleet.lasts) ** wears / age
    right["fleet_cost_rate"] = best
    right["cost_rate_now"] = (
        (mend + fail) * fails + (ended - replace) * ends - rate * replace
    )
    yield from fields(
        "RepairOrReplace.unit_decision",
        decision,
        right,
        **{name: size for name in right if name.endswith("saving")},
        cost_rate_now=(mend + fail) * fails
        + (ended + replace) * ends
        + rate * replace,
    )

    def even():
        """What the best way to keep a unit of that frailty saves."""
        found = plan.break_even_frailty(age, just_failed=just)
        if found == 0 or math.isinf(found):
            found = 1e-3 if found == 0 else 1e3
            saved = max(savings(found).values())
            return 0.0 if (saved <= 0) == (found < 1) else saved
        return max(savings(found).values())

    yield Answer(
        "RepairOrReplace.break_even_frailty", even, 0.0, size=2 * replace
    )


def lasting(model, kind: str, ask, times, failed, lasts, mean: float):
    """The life of a ``model`` of some ``kind``, which ``ask`` makes: the
    chances of its having ended by each time and of its not having, given
    that it had not by the time before too, and its mean."""
    for name, asked, right in (
        ("ff", lambda: ask().ff(times), failed),
        ("sf", lambda: ask().sf(times), lasts),
        ("mean", lambda: ask().mean(), mean),
    ):
        yield Answer(f"{model.__name__}.{name} {kind}".strip(), asked, right)
    if hasattr(model, "cs"):
        lasts = np.asarray(lasts)
        left = lasts[:-1] > 1e-6  # (where some are left to ask it of)
        yield Answer(
            f"{model.__name__}.cs {kind}".strip(),
            lambda: ask().cs(np.diff(times)[left], times[:-1][left]),
            (lasts[1:] / np.maximum(lasts[:-1], 1e-300))[left],
        )


def mean_life(chain: Chain) -> float:
    """The mean time a chain takes to a state it stays in: were it put back
    at its start at a rate of 1 each time, the time out of such states for
    each time unit in them."""
    n = len(chain.states)
    rates = chain.rates[:n, :n].copy()
    over = ~(rates > 0).any(1)
    rates[over] += chain.start[:n]
    up, each = averages(rates, np.c_[~over, over].astype(float))
    return float(up / each)


def standing_by(lives, k: int, switches, starts, dormant: float) -> Chain:
    """``k`` units operating and the others waiting, as the guide has it.
    A waiting unit ages at ``dormant`` times the rate, and is passed over
    once dead. As an operating one fails the next in order is switched in,
    which ends it all if the switch fails, and starts, or is lost and the
    next is switched in."""

    def called(state, chance=1.0):
        """What follows with one unit too few operating."""
        waiting = [i for i, unit in enumerate(state) if unit[0] == "waits"]
        if not waiting:
            return [(chance, "over")]
        i = waiting[0]
        ready, begins = switches[i - k], starts[i - k]
        on = [*state[:i], ("on", state[i][1]), *state[i + 1 :]]
        lost = [*state[:i], ("dead", None), *state[i + 1 :]]
        found = [(chance * (1 - ready), "over")]
        found.append((chance * ready * begins, tuple(on)))
        if begins < 1:
            found += called(tuple(lost), chance * ready * (1 - begins))
        return found

    def moves(state):
        if state == "over":
            return
        for i, (doing, stage) in enumerate(state):
            if doing == "dead" or doing == "waits" and not dormant:
                continue
            route, left = stage
            rate = lives[i].rate(stage)
            rate *= dormant if doing == "waits" else 1.0
            unit = (doing, (route, left - 1)) if left > 1 else ("dead", None)
            after = (*state[:i], unit, *state[i + 1 :])
            if left > 1 or doing == "waits":
                yield rate, after, {}
            else:
                for chance, then in called(after):
                    yield rate * chance, then, {}

    start = {}
    for units in itertools.product(*(life.begins() for life in lives)):
        state = tuple(
            ("on" if i < k else "waits", stage)
            for i, (_, stage) in enumerate(units)
        )
        start[state] = math.prod(chance for chance, _ in units)
    return Chain(start, moves)


@drawn("a chain of the units' stages")
def spares_standing_by(rng):
    """Units operating and others waiting to take over, whose switches may
    fail and which may not start: the arrangement's life."""
    kind = str(rng.choice(["cold", "alike", "cold two", "warm", "steady"]))
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    k = 1 if kind in ("cold", "warm") else 2
    if kind == "steady":
        k = int(rng.integers(1, 4))
    n = k + int(rng.integers(1, 3))
    most = {"steady": 1, "alike": 3}.get(kind, 4)
    lives = [
        a_time(rng, mean * float(10 ** rng.uniform(-0.5, 0.5)), most)
        for _ in range(n)
    ]
    if kind == "alike":
        lives = [lives[0]] * n
    sure = rng.random() < 0.4
    switches, starts = np.ones(n - k), np.ones(n - k)
    if not sure:
        switches = rng.uniform(0.7, 1.0, n - k)
        starts = rng.uniform(0.7, 1.0, n - k)
    dormant = (
        float(rng.uniform(0.02, 1)) if kind in ("warm", "steady") else 0.0
    )
    chain = standing_by(lives, k, switches, starts, dormant)
    steps = np.array([1, 10, 50, 100, 200, 500, 1000, 10000])
    seen = chain.follow(steps, mean / 100)
    model = functools.cache(
        lambda: StandbyModel(
            [life.model() for life in lives],
            k,
            switching_probability=list(switches),
            dormancy_factor=dormant,
            start_probability=list(starts),
        )
    )
    yield from lasting(
        StandbyModel,
        kind,
        model,
        steps * mean / 100,
        seen.probability(lambda state: state == "over"),
        seen.probability(lambda state: state != "over"),
        mean_life(chain),
    )


@drawn("the convolution of the two lives, summed by Gauss's rule")
def one_spare(rng):
    """A unit and a cold spare of any lives, by times from a hundredth of
    a mean life on; and the mean life of several."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    lives = [
        a_life(rng, mean * 10 ** rng.uniform(-0.5, 0.5))
        for _ in range(int(rng.integers(2, 5)))
    ]
    first, second = lives[:2]
    times = mean * 10 ** np.sort(rng.uniform(-2, 2, 6))
    over, left = zip(*(one_after_another(first, second, t) for t in times))
    pair = functools.cache(
        lambda: StandbyModel([first.model(), second.model()])
    )
    yield Answer("StandbyModel.ff pair", lambda: pair().ff(times), over)
    yield Answer("StandbyModel.sf pair", lambda: pair().sf(times), left)
    many = [Life(x.modes, x.offset, x.dead) for x in lives]
    switch, begins = rng.uniform(0.5, 1, 2)
    right = 0.0
    for life in many[:0:-1]:
        own = begins * (1 - life.dead) * life.mean
        right = switch * (own + right)
    right += (1 - many[0].dead) * many[0].mean
    yield Answer(
        "StandbyModel.mean any lives",
        lambda: StandbyModel(
            [life.model() for life in many],
            switching_probability=switch,
            start_probability=begins,
        ).mean(),
        right,
    )


@drawn("a chain of the stages")
def wearing_through_stages(rng):
    """A component that wears through stages of less and less capacity
    before it fails."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    stages = [
        a_time(rng, mean * float(10 ** rng.uniform(-1, 0.5)))
        for _ in range(int(rng.integers(1, 5)))
    ]
    levels = [float(x) for x in np.sort(rng.integers(1, 200, len(stages)))]

    def moves(state):
        at, stage = state
        if at == len(stages):
            return
        rate, (route, left) = stages[at].rate(stage), stage
        if left > 1:
            yield rate, (at, (route, left - 1)), {}
        elif at + 1 == len(stages):
            yield rate, (at + 1, None), {}
        else:
            for chance, begun in stages[at + 1].begins():
                yield rate * chance, (at + 1, begun), {}

    chain = Chain(
        {(0, begun): chance for chance, begun in stages[0].begins()}, moves
    )
    total = math.fsum(stage.mean for stage in stages)
    steps = np.array([1, 10, 50, 100, 200, 500, 1000])
    seen = chain.follow(steps, total / 100)
    times = steps * total / 100
    by_stage = np.array(
        [
            seen.probability(lambda state, i=i: state[0] == i)
            for i in range(len(stages) + 1)
        ]
    )
    node = functools.cache(
        lambda: DegradingNode(
            [(c, stage.model()) for c, stage in zip(levels[::-1], stages)]
        )
    )
    yield from lasting(
        DegradingNode,
        "",
        node,
        times,
        by_stage[-1],
        by_stage[:-1].sum(0),
        total,
    )
    yield Answer(
        "DegradingNode.stage_probabilities",
        lambda: node().stage_probabilities(times),
        by_stage[:-1],
    )
    at = int(rng.integers(0, len(steps)))
    each = {0.0: by_stage[-1, at]}
    for level, chance in zip(levels[::-1], by_stage[:-1, at]):
        each[level] = each.get(level, 0.0) + chance

    def spread():
        found = node().capacity_distribution(times[at])
        given = dict(zip(found.levels, found.probabilities))
        return [given.get(level, 0.0) for level in each]

    yield Answer(
        "DegradingNode.capacity_distribution", spread, list(each.values())
    )


@drawn("a chain of its states")
def known_states(rng):
    """A component whose states and rates are known: its probability of
    each over time and in the long run, how often it fails, and the life
    until it first does."""
    many = int(rng.integers(2, 7))
    states = [f"state {i}" for i in range(many)]
    works = int(rng.integers(1, many))
    # A way through every state and back, and others at random.
    ways = [(i, (i + 1) % many) for i in range(many)]
    ways += [
        (i, j)
        for i in range(many)
        for j in range(many)
        if i != j and (i, j) not in ways and rng.random() < 0.3
    ]
    unit = 10 ** rng.uniform(-6, 1)
    rates = {way: float(unit * 10 ** rng.uniform(0, 3)) for way in ways}
    start = int(rng.integers(0, works))
    levels = [float(c) for c in rng.integers(1, 4, works)]
    levels += [0.0] * (many - works)

    def moves(state):
        for (i, j), rate in rates.items():
            if i == state:
                yield rate, j, {"failures": 1.0} if i < works <= j else {}

    component = functools.cache(
        lambda: MarkovComponent(
            states,
            {(states[i], states[j]): rate for (i, j), rate in rates.items()},
            capacity=dict(zip(states, levels)),
            start=states[start],
        )
    )
    chain = Chain({start: 1.0}, moves)
    steps = np.array([1, 10, 100, 1000, 10_000])
    step = float(10 ** rng.uniform(-4, -2)) / unit
    times = steps * step
    seen = chain.follow(steps, step)
    each = np.array(
        [seen.probability(lambda s, i=i: s == i) for i in chain.states]
    )
    order = [chain.states.index(i) for i in range(many)]
    each = each[order]
    said = "MarkovComponent."

    def by_state(asked):
        return lambda: np.array([asked()[state] for state in states])

    yield Answer(
        said + "state_probabilities",
        by_state(lambda: component().state_probabilities(times)),
        each,
    )
    yield Answer(
        said + "stage_probabilities",
        lambda: component().stage_probabilities(times),
        each[:works],
    )
    up = each[:works].sum(0)
    down = each[works:].sum(0)
    yield Answer(
        said + "point_availability",
        lambda: component().point_availability(times),
        up,
    )
    yield Answer(
        said + "point_unavailability",
        lambda: component().point_unavailability(times),
        down,
    )
    apart = np.array(sorted(set(levels)))
    yield Answer(
        said + "capacity_distribution",
        lambda: component().capacity_distribution(times).probabilities,
        [each[np.array(levels) == level].sum(0) for level in apart],
    )
    long = chain.long_run()
    working = np.array([long[i] for i in range(works)])
    yield Answer(
        said + "stage_fractions",
        lambda: component().stage_fractions(),
        working / working.sum(),
    )
    yield Answer(
        said + "steady_state",
        by_state(lambda: component().steady_state()),
        [long[i] for i in range(many)],
    )
    for name, right in (
        ("mean_availability", sum(long[i] for i in range(works))),
        ("mean_unavailability", sum(long[i] for i in range(works, many))),
        ("failure_frequency", long["failures"]),
    ):
        yield Answer(
            said + name,
            functools.partial(lambda name: getattr(component(), name)(), name),
            right,
        )
    # One with no way back from its failed states, from new: its life.
    ends = {(i, j): rate for (i, j), rate in rates.items() if i < works}
    met = sorted({state for way in ends for state in way})
    once = functools.cache(
        lambda: MarkovComponent(
            [states[i] for i in met],
            {(states[i], states[j]): rate for (i, j), rate in ends.items()},
            up=states[:works],
        )
    )
    chain = Chain(
        {0: 1.0},
        lambda state: moves(state) if state < works else (),
    )
    seen = chain.follow(steps, step)
    alive = seen.probability(lambda state: state < works)
    failed = seen.probability(lambda state: state >= works)
    yield from lasting(
        MarkovComponent,
        "",
        once,
        times,
        failed,
        alive,
        mean_life(chain),
    )
    leaving = np.zeros(len(steps))
    for (i, j), rate in ends.items():
        if j >= works:
            at = seen.probability(lambda state, i=i: state == i)
            leaving = leaving + rate * at
    yield Answer(said + "df", lambda: once().df(times), leaving)
    # (Where some are left to ask it of.)
    left = alive > SMALLEST
    yield Answer(
        said + "hf",
        lambda: once().hf(times[left]),
        leaving[left] / alive[left],
    )
    yield Answer(
        said + "Hf", lambda: once().Hf(times[left]), -np.log(alive[left])
    )
    asked = (failed > 1e-9) & (alive > 1e-6)
    yield Answer(said + "qf", lambda: once().qf(failed[asked]), times[asked])
    draws = functools.cache(lambda: once().random(2000, seed=1))
    yield Answer(
        said + "random",
        lambda: draws().mean(),
        mean_life(chain),
        standard_error=lambda _: draws().std() / math.sqrt(2000),
    )


@drawn("closed form: so many gamma lives in a row, each after its own wait")
@drawn_again
def just_after_it_can_fail_again(rng):
    """The failures of a part that cannot fail for a while after it is put in
    and may well at once after that, by some moments after two, three and
    more of those whiles: some dead on arrival, and from an age."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    stages = float(np.exp(rng.uniform(math.log(0.111), math.log(0.5))))
    sure = float(mean * 10 ** rng.uniform(-1, 0.3))
    dead = float(rng.uniform(0.01, 0.2)) if rng.random() < 0.3 else 0.0
    age = float(sure * rng.uniform(0, 1)) if rng.random() < 0.4 else 0.0
    model = surv.Gamma.from_params(
        [stages, stages / mean], gamma=sure, **({"f0": dead} if dead else {})
    )
    whiles = rng.integers(1, 6, 6)
    since = mean * 10 ** rng.uniform(-6, -1, 6)
    order = np.argsort(sure * whiles + since)
    whiles, since = whiles[order], since[order]
    k = np.arange(1, 7)
    ran = np.maximum(sure * (whiles[:, None] - k) + since[:, None], 0.0)
    ran[whiles[:, None] < k] = 0.0
    live = special.gammainc(stages * k, ran * stages / mean).sum(axis=1)
    # (Each that works comes after the dead ones, and the first if it is new.)
    right = (live + (0.0 if age else dead)) / (1 - dead)
    yield Answer(
        "NonRepairable.failures, just after it can fail again",
        lambda: NonRepairable(model)
        .failures(sure * whiles + since - age, age=age)
        .expected_failures,
        right,
    )
