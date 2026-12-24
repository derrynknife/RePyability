"""What an independent review of the single parts, the calendar, the money and
the spares found that no other problem notices, or draws.

Stops on known dates or every so many days, worked out in days and not in a
part's own time; a life read off its records; a test done at once or cut
short; fleets under different loads; replacements that take a time of any
length; spares for parts that are not alike, on dates or tests, or given by
their figures alone; rates known within a range, runs known for some days, and
seasons from one day to another; prices that vary; and money that all but
keeps its worth.
"""

import datetime
import functools
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import surpyval as surv
from scipy import linalg, signal, special, stats
from scipy.optimize import brentq
from surpyval import JointFrailty
from surpyval.recurrent import CoxLewis

from repyability import (
    NonRepairable,
    Opportunities,
    Opportunity,
    Repairable,
    RepairableRBD,
    RepairOrReplace,
    Timeline,
    failure_finding_window,
    layered_cost_rate,
    operating_schedule_value,
    optimal_failure_finding_interval,
    optimal_layered_visits,
)
from repyability.maintenance import (
    ConditionPolicy,
    ImperfectRepair,
    Prices,
    UnitPlan,
)
from repyability.schedule import (
    Condition,
    DutyPlan,
    Package,
    PackageTask,
    Rate,
    Recurrence,
    Replaces,
    Roster,
    Runs,
    Season,
    Services,
    Shifts,
    Strategy,
    Task,
    Usage,
    UsageForecast,
    failures_by_period,
    task_value,
)
from repyability.tests.accuracy.lives import (
    GAUSS,
    Fleet,
    Life,
    a_life,
    halved,
    least,
    on_dates,
    on_shuts,
    replacements,
    summed,
)
from repyability.tests.accuracy.shared import on_order_of
from repyability.tests.accuracy.single_parts import (
    SEEN,
    a_rate,
    an_age,
    eac,
    fails_within,
    fields,
    hidden,
    kept,
    least_eac,
    prices,
)
from repyability.tests.accuracy.spares import Part, added, swapped
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    problem,
)

YEAR = 365.25


def many(rng, low: float, high: float) -> float:
    """A number between two, drawn by its logarithm."""
    return float(np.exp(rng.uniform(math.log(low), math.log(high))))


# -- stops, in days -----------------------------------------------------------


@dataclass(frozen=True)
class Stops:
    """A part replaced in no time when it fails, for ``failure``, and at some
    of the stops on whole ``days``, for ``price``; money loses its worth at
    ``rate`` a day, and nothing counts from day ``end`` on."""

    life: Life
    days: Tuple[int, ...]
    end: int
    failure: float
    price: float
    rate: float

    def cost(self, always: bool) -> float:
        """What a new part and those after it cost, replaced at every stop
        (``always``) or only where that is the cheaper."""
        return float(
            halved(functools.partial(self._cost, always), 1, agree=1e-5)
        )

    def _cost(self, always: bool, m: int) -> float:
        """The same with ``m`` steps a day, from the last day back. A part is
        known by the step it was put in at. Those that fail in a step do so
        in the middle of it, and the next is put in evenly through it."""
        h, last = 1 / m, self.end * m
        ages = np.arange(last + 1) * h
        lasts = self.life.lasts(ages)
        fails = np.diff(self.life.failed(ages))  # in each step of its age
        worth = np.exp(-self.rate * ages)
        now = fails * worth[:-1] * math.exp(-self.rate * h / 2)
        marks = [0, *(day * m for day in self.days), last]
        ahead = np.zeros(last + 1)  # by when it was put in
        for low, high in reversed(list(zip(marks, marks[1:]))):
            if high < last:
                new = self.price + ahead[high]
                ahead[:high] = new if always else np.minimum(ahead[:high], new)
            left = worth[high - low] * ahead
            # New parts put in at each step of this stretch, from its end.
            g = np.zeros(high - low + 1)
            g[-1] = ahead[high]
            spent = np.zeros(high - low)
            for u in range(high - low - 1, -1, -1):
                go = high - low - u
                found = now[0] * (self.failure + g[u + 1] / 2)
                found += now[1:go] @ spent[u + 1 :]
                found += lasts[go] * worth[go] * ahead[low + u]
                g[u] = found / (1 - now[0] / 2)
                spent[u] = self.failure + (g[u] + g[u + 1]) / 2
            # And those in since before it, the oldest first.
            if low:
                since = np.arange(low, 0, -1)
                weighed = spent * worth[: high - low]
                weighed = weighed * math.exp(-self.rate * h / 2)
                failing = signal.fftconvolve(
                    fails[1:high], weighed[::-1], "valid"
                )[::-1]
                alive = np.maximum(lasts[since], 1e-300)
                ahead[:low] = failing + lasts[since + high - low] * left[:low]
                ahead[:low] /= alive
            ahead[low] = g[0]
        return ahead[0]


def unless_too_long(ask):
    """What ``ask`` gives; or that it is refused, where the package says that
    this takes minutes, and what to ask instead."""
    try:
        return ask()
    except ValueError as refusal:
        if "long cycle" not in str(refusal):
            raise
        raise NotImplementedError(str(refusal)) from refusal


def a_wearing_life(rng, mean: float) -> Life:
    """A life of one mode whose failures come ever faster at first, and at
    times none before some age."""
    life = a_life(rng, mean, wears=True, shares=False)
    return Life(((1.0, *life.modes[-1][1:]),), life.offset)


@drawn("the cost to go, from the last day back, on steps halved")
def stops_on_known_dates(rng):
    """A part that may be replaced only at stops on given dates, until it is
    given up: the cost of doing so at each of them, and the least there
    is."""
    yield from on_known_dates(rng, a_wearing_life(rng, many(rng, 100, 2000)))


@drawn("the cost to go, from the last day back, on steps halved")
def stops_for_a_part_that_settles(rng):
    """The same of a part whose failures come ever slower."""
    mean, shape = many(rng, 100, 2000), float(rng.uniform(0.6, 0.95))
    scale = mean / math.gamma(1 + 1 / shape)
    life = Life(((1.0, "weibull", scale, shape),), 0.0)
    yield from on_known_dates(rng, life)


def on_known_dates(rng, life: Life):
    """The answers of a part of a ``life`` at stops on given dates."""
    end = int(rng.integers(300, 1500))
    days = rng.choice(np.arange(10, end), int(rng.integers(1, 5)), False)
    days = tuple(sorted(int(day) for day in days))
    failure = float(10 ** rng.uniform(1, 5))
    price = failure * many(rng, 1e-3, 0.9)
    discount = float(rng.choice([0.0, rng.uniform(0.01, 0.2)]))
    rate = math.log1p(discount) / YEAR
    stops = Stops(life, days, end, failure, price, rate)
    start = datetime.date(2027, 1, 1)
    start += datetime.timedelta(int(rng.integers(400)))

    def date(day: int) -> str:
        return str(start + datetime.timedelta(day))

    part = NonRepairable(
        life.model(),
        planned_cost=0.95 * failure,
        unplanned_cost=failure,
        opportunity_cost=price,
    )
    site = Opportunities(
        [Opportunity("stop", dates=[date(day) for day in days])],
        any_day=False,
    )
    asked = {
        "now": date(0),
        "unit": "days",
        "horizon": date(end),
        "discount": discount,
    }
    span = -math.expm1(-rate * end) / rate if rate else end
    said = "NonRepairable."
    every, best = stops.cost(True), stops.cost(False)
    for timing in ("half_step", "exact"):
        ask = functools.partial(
            part.opportunity_policy_cost,
            site,
            {"stop": 0.0},
            failure_timing=timing,
            **asked,
        )
        yield from fields(
            f"{said}opportunity_policy_cost on dates, {timing}",
            ask,
            {"cost": every, "eac": every / span * YEAR},
        )
        yield Answer(
            f"{said}optimal_opportunity_policy on dates, {timing}",
            functools.partial(
                lambda timing: part.optimal_opportunity_policy(
                    site, failure_timing=timing, **asked
                ).cost,
                timing,
            ),
            best,
        )
    # The same in the part's own time.
    clock = Opportunities(
        [Opportunity("stop", dates=[float(day) for day in days])],
        any_day=False,
    )
    yield Answer(
        said + "opportunity_policy_cost at given times",
        lambda: part.opportunity_policy_cost(
            clock, {"stop": 0.0}, horizon=float(end), discount_rate=rate
        ),
        every,
    )
    yield Answer(
        said + "optimal_opportunity_policy at given times",
        lambda: part.optimal_opportunity_policy(
            clock, horizon=float(end), discount_rate=rate
        ).npv,
        best,
    )
    # With no day to give it up, what it costs to the end of the last stop's
    # day.
    yield Answer(
        said + "opportunity_policy_cost dated_cost",
        lambda: part.opportunity_policy_cost(
            site, {"stop": 0.0}, now=date(0), unit="days"
        ).dated_cost,
        Stops(life, days, days[-1] + 1, failure, price, 0.0).cost(True),
    )


@drawn("a chain over where between two stops each part is put in (lives)")
def stops_every_so_many_days(rng):
    """A part replaced at a stop every so many days once it is of some age,
    or at the best age: what that costs a year, in today's money or not,
    however it is worked out."""
    life = a_wearing_life(rng, many(rng, 100, 2000))
    gap = int(rng.integers(max(life.mean / 6, 5), life.mean * 2))
    if life.offset:
        life = Life(life.modes, max(round(8 * life.offset / gap), 1) * gap / 8)
    failure = float(10 ** rng.uniform(1, 5))
    price = failure * many(rng, 1e-3, 0.9)
    age = (float(rng.integers(0, 24)) + 0.5) * gap / 8
    discount = float(rng.uniform(0.01, 0.2))
    part = NonRepairable(
        life.model(),
        planned_cost=0.95 * failure,
        unplanned_cost=failure,
        opportunity_cost=price,
    )
    site = Opportunities(
        [Opportunity("stop", every=f"{gap} days")], any_day=False
    )

    def work(rate, n):
        return on_shuts(life, gap, [(0.0, age, price)], failure, rate, None, n)

    def asked(given, timing):
        ask = functools.partial(
            part.opportunity_policy_cost,
            site,
            {"stop": age},
            unit="days",
            discount=given,
            failure_timing=timing,
        )
        return unless_too_long(ask).cost

    said = "NonRepairable.opportunity_policy_cost every so many days, "
    for given in (None, discount):
        rate = math.log1p(given or 0.0) / YEAR
        right = float(
            halved(functools.partial(work, rate), 16, agree=1e-4, most=5)
        )
        for timing in ("half_step", "exact"):
            yield Answer(
                said + timing + (", discounted" if given else ""),
                functools.partial(asked, given, timing),
                right * YEAR,
            )
    clock = Opportunities([Opportunity("stop", period=gap)], any_day=False)
    n = 32

    def cost(cells, finer=1) -> float:
        at = (0.0, float(cells) * gap / n, price)
        return on_shuts(life, gap, [at], failure, 0.0, None, n * finer)

    last = max(2 * n, round(4 * life.mean / gap * n))
    tried = np.unique(np.linspace(0, last, 40).astype(int))
    i = int(np.argmin([cost(cells) for cells in tried]))
    near = np.arange(tried[max(i - 1, 0)], tried[min(i + 1, 39)] + 1)
    near = near[:: max(1, near.size // 60)]
    # And between those, on cells an eighth as long.
    at = near[int(np.argmin([cost(cells) for cells in near]))]
    apart = np.diff(near).max(initial=1)
    nearer = at + apart * np.arange(-8, 9) / 8
    best = min(cost(cells, 8) for cells in nearer[nearer >= 0])
    best = min(best, eac(life, 0.0, failure, 0.0, math.inf))
    for method in ("dp", "integration"):
        yield Answer(
            f"NonRepairable.optimal_opportunity_policy by {method}",
            functools.partial(
                lambda method: part.optimal_opportunity_policy(
                    clock, method=method
                ).cost_rate,
                method,
            ),
            best,
        )


@drawn("each stretch between two stops on its own (lives.on_dates)")
def counted_between_free_stops(rng):
    """A part replaced for nothing at every stop, so whatever its age: how
    many fail in windows that may end as a stop comes. (Whether one just put
    in is replaced too is all the same to the cost, so not how many are.)"""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_wearing_life(rng, mean)
    step = mean * many(rng, 0.03, 0.3)
    if life.offset:
        life = Life(life.modes, max(1, round(life.offset / step)) * step)
    gap = int(rng.integers(2, 9))
    ends = np.sort(rng.choice(np.arange(1, 25), 2, replace=False))
    if rng.random() < 0.6:
        ends[0] = gap  # as the first stop comes
        ends[1] = max(ends[1], gap + 1)
    start, end = (float(e) * step for e in ends)
    part = NonRepairable(
        life.model(),
        planned_cost=1.0,
        unplanned_cost=5.0,
        opportunity_cost=0.0,
    )
    policy = part.optimal_opportunity_policy(
        Opportunities([Opportunity("stop", period=gap * step)], any_day=False)
    )
    found = functools.cache(
        lambda: part.counts_by_window([start, end], calendar=policy)
    )
    dates = [k * gap * step for k in range(1, 25 // gap + 1)]
    dated = functools.cache(
        lambda: part.counts_by_window([start, end], replace_at=dates)
    )
    for k, (low, high) in enumerate(((0.0, start), (start, end))):
        table = on_dates(life, dates, low, high, unit=step)
        number, _ = np.indices(table.shape)
        fails = float((table * number).sum())
        yield Answer(
            "NonRepairable.counts_by_window failures, between stops",
            functools.partial(lambda k: found().expected_failures[k], k),
            fails,
            size=max(fails, SEEN),
        )
        yield Answer(
            "NonRepairable.counts_by_window failures, at dates",
            functools.partial(lambda k: dated().expected_failures[k], k),
            fails,
            size=max(fails, SEEN),
        )
        yield Answer(
            "NonRepairable.counts_by_window planned, at dates",
            functools.partial(lambda k: dated().expected_planned[k], k),
            sum(low <= date * (1 + 1e-12) and date < high for date in dates),
        )


# -- one part, its other answers ----------------------------------------------


@drawn("sums over the straight lines of its survival")
def a_life_read_off_its_records(rng):
    """A part whose life is the share of some units left after each failed,
    a straight line from one to the next: what replacing it at an age costs,
    and the best age."""
    x = np.sort(1000 * rng.weibull(float(rng.uniform(1.5, 6)), 30))
    x = x[: int(rng.integers(5, 31))]
    ages = np.r_[0.0, x]
    left = 1 - np.arange(ages.size) / x.size
    planned, unplanned = prices(rng)
    part = NonRepairable(
        surv.KaplanMeier.fit(x),
        planned_cost=planned,
        unplanned_cost=unplanned,
    )
    rate = float(rng.uniform(0.01, 1)) / float(x[-1])

    def lasts(t):
        return np.interp(t, ages, left)

    def by(rate: float, at: np.ndarray) -> tuple:
        """The cost rate at each of the ages ``at``, among them every bend,
        and the time in service up to each."""
        width, then = np.diff(at), np.exp(-rate * at)
        lost = lasts(at[:-1]) - lasts(at[1:])  # evenly over each stretch
        paid = lost
        if rate:
            paid = lost / width * -np.diff(then) / rate
        served = summed(lambda t: np.exp(-rate * t) * lasts(t), at)
        served, paid = np.cumsum(served), np.cumsum(paid)
        cost = planned * then[1:] * lasts(at[1:]) + unplanned * paid
        return cost / served, served

    age = float(rng.uniform(0.05, 1) * x[-1])
    cost, served = by(0.0, np.unique(np.r_[ages[ages < age], age]))
    yield Answer(
        "NonRepairable.cost_rate off records",
        lambda: part.cost_rate(age),
        cost[-1],
    )
    yield Answer(
        "NonRepairable.avg_replacement_time off records",
        lambda: part.avg_replacement_time(age),
        served[-1],
    )
    fine = np.unique(np.r_[ages, np.linspace(0, x[-1], 40_001)])
    said = "NonRepairable.optimal_replacement_policy off records, "
    yield Answer(
        said + "cost_rate",
        lambda: part.optimal_replacement_policy().cost_rate,
        by(0.0, fine)[0].min(),
    )
    yield Answer(
        said + "eac",
        lambda: part.optimal_replacement_policy(discount_rate=rate).eac,
        by(rate, fine)[0].min(),
    )


@drawn("the textbook's integrals, summed by Gauss's rule (single_parts)")
def what_waiting_adds(rng):
    """A replacement that waits for the next of some visits, one of them at
    times on the day it is due; and what a delay, some slack and a service
    add, and the best age beside them."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    costs = prices(rng)
    age = an_age(rng, life)
    part = NonRepairable(
        life.model(), planned_cost=costs[0], unplanned_cost=costs[1]
    )
    due, late = np.sort(life.mean * 10 ** rng.uniform(-1.5, 0.3, 2)).tolist()
    visits = [due / 2, late, 3 * late, 2 * late]
    done = late
    if rng.random() < 0.6:
        visits.append(due)
        done = due
    yield from fields(
        "NonRepairable.cost_of_waiting_for_visit of some visits",
        lambda: part.cost_of_waiting_for_visit(age, due, visits),
        {
            "failure_probability_done": fails_within(life, done, age),
            "cost_done": kept(life, age, done, *costs, 0.0)[0],
            "delay": done - due,
        },
        delay=due,
    )
    chance = float(rng.uniform(0.05, 0.9))
    risks = [fails_within(life, t, age) for t in (due, late)]
    yield from fields(
        "NonRepairable.delay_effect",
        lambda: part.delay_effect(age, due, late, weight=chance),
        {"expected_added_failure_probability": chance * (risks[1] - risks[0])},
        expected_added_failure_probability=risks[1],
    )
    young = [float(life.failed(t)) for t in (due, late)]
    yield from fields(
        "NonRepairable.slack_effect",
        lambda: part.slack_effect(due, late - due),
        {"added_risk": young[1] - young[0]},
        added_risk=young[1],
    )
    if life.never:
        return
    ever = eac(life, *costs, 0.0, math.inf)
    best = min(least_eac(life, *costs, 0.0)[1], ever)
    yield from fields(
        "NonRepairable.renewal_forecast",
        lambda: part.renewal_forecast(late, due, resets=True),
        {"best_cost_rate": best},
    )


@drawn("the best age, over all ages, a little better than none")
def where_replacing_barely_pays(rng):
    """A part whose best age for a planned replacement saves next to nothing
    on running it to failure: which of the two to do."""
    shape = float(rng.uniform(1.5, 4))
    life = Life(((1.0, "weibull", 1000.0, shape),))
    ever = 1.0 / life.mean
    # The planned price at which the best age saves this share, by halving.
    saves = many(rng, 2e-3, 1e-2)
    low, high = 0.05, 0.99
    for _ in range(25):
        planned = (low + high) / 2
        gain = 1 - least_eac(life, planned, 1.0, 0.0)[1] / ever
        low, high = (planned, high) if gain > saves else (low, planned)
    part = NonRepairable(
        life.model(), planned_cost=planned, unplanned_cost=1.0
    )
    yield Answer(
        "NonRepairable.optimal_replacement_policy cost_rate, barely less",
        lambda: part.optimal_replacement_policy().cost_rate,
        least_eac(life, planned, 1.0, 0.0)[1],
    )


# -- tests --------------------------------------------------------------------


@drawn("closed forms of a constant failure rate, from test to test")
def tested_at_once_and_cut_short(rng):
    """A device of a constant failure rate, a test of which takes some time:
    the first done now, and the last perhaps not over by the end."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    fails, off = 1 / mean, mean * many(rng, 0.02, 0.3)
    gaps = off + mean * 10 ** rng.uniform(-1.5, 0.3, int(rng.integers(2, 6)))
    tests = np.r_[0.0, np.cumsum(gaps[:-1])]
    if rng.random() < 0.3:
        tests = tests[1:]
    end = float(tests[-1] + off * rng.uniform(0.1, 0.9))
    if rng.random() < 0.2:
        end = float(np.cumsum(gaps)[-1])
    rate, meets = (
        float(rng.uniform(0.1, 1)) / mean,
        many(rng, 0.1, 5) / mean,
    )
    test, repair = (float(x) for x in 10 ** rng.uniform(0, 2, 2))
    harm = float(10 ** rng.uniform(1, 4))

    def spans(rate, a, b):
        return (np.exp(-rate * a) - np.exp(-rate * b)) / rate

    # In service from the start or a test's end up to the next test.
    begins = np.minimum(np.r_[0.0, tests + off], end)
    ends = np.r_[tests, end]
    ends = np.maximum(ends, begins)
    long = ends - begins
    found = -np.expm1(-fails * long[:-1])
    failed = float((long + np.expm1(-fails * long) / fails).sum())
    testing = float(np.minimum(end - tests, off).sum())
    worth = spans(rate, begins, ends)
    worth -= np.exp(fails * begins) * spans(rate + fails, begins, ends)
    down = worth.sum() + spans(rate, tests, np.minimum(tests + off, end)).sum()
    then = np.exp(-rate * tests)
    right = {
        "failures_found": found.sum(),
        "failed_time": failed,
        "mean_unavailability": (failed + testing) / end,
        "demands_on_failed": meets * (failed + testing),
        "cost": test * tests.size
        + repair * found.sum()
        + harm * meets * (failed + testing),
        "present_value": then @ (test + repair * found) + harm * meets * down,
    }
    yield from fields(
        "failure_finding_window",
        lambda: failure_finding_window(
            NonRepairable(surv.Exponential.from_params([fails])),
            tests,
            end,
            test_cost=test,
            repair_cost=repair,
            demand_rate=meets,
            consequence_cost=harm,
            discount_rate=rate,
            demands_reveal=False,
            test_duration=off,
        ),
        right,
    )


@drawn("the sum over the tests (single_parts.hidden)")
def how_seldom_a_demand_is_missed(rng):
    """The longest time between tests of a device for no more demands an
    hour missed than some."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_wearing_life(rng, mean)
    every = mean * many(rng, 0.03, 1)
    meets = many(rng, 0.01, 10) / mean
    limit = meets * hidden(life, every, 0.0, False)[2]
    yield Answer(
        "optimal_failure_finding_interval demands missed",
        lambda: meets
        * hidden(
            life,
            optimal_failure_finding_interval(
                NonRepairable(life.model()),
                target_multiple_failure_rate=limit,
                demand_rate=meets,
            ).interval,
            0.0,
            False,
        )[2],
        limit,
    )


# -- a fleet of units that differ ---------------------------------------------


class Spread(Fleet):
    """A fleet whose units' frailties have logarithms drawn from a normal
    distribution of mean 0 and variance ``varies``."""

    @functools.cached_property
    def units(self) -> tuple:
        x, w = np.polynomial.legendre.leggauss(200)
        z = 9 * x
        return (
            np.exp(math.sqrt(self.varies) * z),
            9 * w * np.exp(-z * z / 2) / math.sqrt(2 * math.pi),
        )


@drawn("quadrature over the frailties and over the time ahead")
def mended_or_replaced_under_a_load(rng):
    """A fleet of units that differ, under a load that has each fail and be
    written off sooner (or later): what mending on costs, and replacing at
    the best age or count of failures."""
    often, wears = 1000 * many(rng, 0.1, 10), float(rng.uniform(1.5, 4))
    faster, lasts = float(rng.uniform(1, 3)), often * many(rng, 1, 5)
    varies, ties = many(rng, 0.05, 0.5), float(rng.uniform(0, 1.2))
    mend, replace, fail = (float(x) for x in 10 ** rng.uniform(1, 4, 3))
    ended, load = replace + fail, float(rng.uniform(-1, 1.5))
    fails, ends = (float(x) for x in rng.uniform(0.1, 1, 2))
    log = bool(rng.random() < 0.5)
    rate = a_rate(rng) if rng.random() < 0.5 else 0.0
    # Each hazard is multiplied by the exponential of its share of the load.
    fleet = (Spread if log else Fleet)(
        often * math.exp(-fails * load / faster),
        faster,
        lasts * math.exp(-ends * load / wears),
        wears,
        varies,
        ties,
        mend + fail,
        ended,
        rate,
    )
    plan = RepairOrReplace(
        JointFrailty.from_params(
            (often, faster),
            (lasts, wears),
            varies,
            ties,
            beta=[fails],
            gamma=[ends],
            family="lognormal" if log else "gamma",
        ),
        repair_cost=mend,
        replacement_cost=replace,
        failure_cost=fail,
        discount_rate=rate,
        Z=[load],
    )

    def by_age(until):
        cost, time = fleet.kept(fleet.units, 0.0, until, replace)
        return cost / time

    cost, time = fleet.kept(fleet.units, 0.0)
    keep = cost / time
    counts = min(
        cost / time
        for cost, time in fleet.counted(fleet.units, 0.0, fail + replace)
    )
    aged = least(
        by_age,
        1e-2 * min(fleet.often, fleet.lasts),
        20 * fleet.lasts,
        points=50,
        thirds=20,
    )[1]
    yield from fields(
        "RepairOrReplace.fleet_policy",
        lambda: plan.fleet_policy(uncertainty=False),
        {
            "keep_repairing_cost_rate": keep,
            "age_cost_rate": min(aged, keep),
            "failure_count_cost_rate": counts,
            "cost_rate": min(keep, counts, aged),
        },
    )


# -- money --------------------------------------------------------------------


@drawn("a chain of the unit up, and down for one or two stages")
def replaced_in_a_time_of_any_length(rng):
    """A unit that fails at a rate its load sets, run harder and easier by
    turns, each replacement taking a time that varies: what it earns and
    costs, now and not, and in each stretch."""
    scale = 1000 * 10 ** rng.uniform(-1, 1.5)
    by_load, loads = float(rng.uniform(0.2, 1.5)), rng.uniform(0, 2, 3)
    until = scale * many(rng, 0.3, 5)
    starts = np.r_[0.0, np.sort(rng.uniform(0.1, 0.9, 2))] * until
    earns = 10 ** rng.uniform(0, 3) / scale * rng.uniform(0.2, 2, 3)
    price, rate = float(10 ** rng.uniform(0, 3)), a_rate(rng)
    stages, off = int(rng.integers(1, 3)), scale * many(rng, 1e-3, 0.3)
    back = stages / off
    model = surv.WeibullPH.fit(
        np.array([500.0, 1000.0, 1500.0, 125.0, 250.0, 375.0]),
        Z=np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]]),
    ).with_params([scale, 1.0, by_load])
    if stages == 1:
        gone = surv.Exponential.from_params([back])
    else:
        gone = surv.Gamma.from_params([float(stages), back])

    def through(rate: float) -> np.ndarray:
        """The failures (a column) and the time up in each stretch, weighed
        by what money is worth then."""
        now, found = np.r_[1.0, np.zeros(stages)], []
        for load, a, b in zip(loads, starts, np.r_[starts[1:], until]):
            fails = math.exp(by_load * load) / scale
            move = np.zeros((stages + 2, stages + 2))
            move[0, 0], move[0, 1] = -fails, fails
            for j in range(1, stages + 1):
                move[j, j], move[j, (j + 1) % (stages + 1)] = -back, back
            move[range(stages + 1), range(stages + 1)] -= rate
            move[0, -1] = 1.0  # the time up
            then = np.r_[now, 0.0] @ linalg.expm(move * (b - a))
            now = then[:-1]
            found.append((fails * then[-1], then[-1]))
        return np.array(found)

    worth, plain = through(rate), through(0.0)
    span = -math.expm1(-rate * until) / rate if rate else until
    value, cost = float(earns @ worth[:, 1]), price * worth[:, 0].sum()
    ask = functools.cache(
        lambda: operating_schedule_value(
            model,
            list(starts),
            [[load] for load in loads],
            list(earns),
            until,
            failure_cost=price,
            down_time=gone,
            discount_rate=rate,
        )
    )
    yield from fields(
        "operating_schedule_value",
        ask,
        {
            "value": value,
            "cost": cost,
            "eac": cost / span,
            "failures": plain[:, 0].sum(),
            "up_time": plain[:, 1].sum(),
            "undiscounted_value": earns @ plain[:, 1],
            "undiscounted_cost": price * plain[:, 0].sum(),
        },
    )
    yield Answer(
        "operating_schedule_value stretches",
        lambda: [[row["cost"], row["up_time"]] for row in ask().stretches],
        np.c_[price * worth[:, 0], plain[:, 1]],
    )


@drawn(
    "closed forms: the mean of a price, a unit up at a look, and the "
    "power law"
)
def prices_and_plans_of_other_kinds(rng):
    """A plan's cost a unit of time where its price varies, where the unit is
    looked at every so long and replaced if it is likely to fail by the next
    time, and where it is mended as it was up to its n-th failure."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    fails, back = 1 / mean, 1 / (mean * many(rng, 1e-3, 0.3))
    middle, spread = float(rng.uniform(1, 6)), float(rng.uniform(0.2, 1.5))
    each = math.exp(middle + spread**2 / 2)
    until = mean * many(rng, 0.1, 5)
    varying = UnitPlan(
        surv.Exponential.from_params([fails]),
        "instant",
        prices=Prices(replace=surv.LogNormal.from_params([middle, spread])),
    )
    said = "UnitPlan.expected_cost_rate "
    yield Answer(
        said + "of a price that varies",
        varying.expected_cost_rate,
        each / mean,
    )
    yield Answer(
        "UnitPlan.expected_cost of a price that varies",
        lambda: varying.expected_cost(until).mean,
        each * until / mean,
    )
    # A constant rate fails by the next look with the same chance always, so
    # below that chance it is replaced at each look at which it is up.
    every = mean * many(rng, 0.05, 2)
    chance = -math.expm1(-fails * every)
    threshold = chance * float(rng.choice([0.5, 1.5]))
    look, planned, failure = (float(x) for x in 10 ** rng.uniform(0, 3, 3))
    up = back / (fails + back)
    looked_at = UnitPlan(
        surv.Exponential.from_params([fails]),
        surv.Exponential.from_params([back]),
        tasks=(
            ConditionPolicy(
                interval=every,
                threshold=min(threshold, 1.0),
                inspection_cost=look,
                cost=planned,
            ),
        ),
        prices=Prices(replace=failure),
    )
    replaced = planned if threshold < chance else 0.0
    yield Answer(
        said + "looked at every so long",
        looked_at.expected_cost_rate,
        up * (fails * failure + (look + replaced) / every),
    )
    power, n = float(rng.uniform(1, 5)), int(rng.integers(1, 9))
    mended = UnitPlan(
        surv.Weibull.from_params([mean, power]),
        "instant",
        imperfect_repair=ImperfectRepair(q=1.0, replace_after=n),
        prices=Prices(repair=look, replace=failure),
    )
    lasts = mean * math.exp(math.lgamma(n + 1 / power) - math.lgamma(n))
    yield Answer(
        said + "replaced at its n-th failure",
        mended.expected_cost_rate,
        (n * look + failure) / lasts,
    )


@drawn("every day of 400 years, which the calendar then repeats")
def money_that_all_but_keeps_its_worth(rng):
    """What a task on the first Monday of every few months, or every so many
    days, costs for ever, where prices rise nearly as fast as money loses its
    worth."""
    net = many(rng, 0.004, 0.045)
    rises = float(rng.uniform(0.01, 0.1))
    discount = (1 + net) * (1 + rises) - 1
    rate, price = math.log1p(net) / YEAR, float(rng.integers(1, 5000))
    start = datetime.date(2027, 1, 1) + datetime.timedelta(
        int(rng.integers(1000))
    )
    if rng.random() < 0.5:
        every, first = int(rng.integers(20, 700)), int(rng.integers(20))
        rule = Recurrence.every(
            every, "days", start + datetime.timedelta(first)
        )
        days = np.array([first])
    else:
        months, every = int(rng.choice([1, 2, 3, 4, 6, 12])), 146_097
        january = datetime.date(start.year, 1, 1)
        rule = Recurrence.monthly(
            weekday="Mon", nth=1, every=months, anchor=january
        )
        at = np.datetime64(start) + np.arange(every)
        month = at.astype("datetime64[M]")
        monday = (at.astype(int) + 3) % 7 == 0
        early = (at - month.astype("datetime64[D]")).astype(int) < 7
        due = (month.astype(int) % 12) % months == 0
        days = np.flatnonzero(monday & early & due)
    npv = price * np.exp(-rate * days).sum() / -math.expm1(-rate * every)
    ask = functools.cache(
        lambda: Task("a task", every=rule, cost=price).long_run_value(
            start, discount, escalation=rises
        )
    )
    yield from fields(
        "Task.long_run_value",
        ask,
        {"npv": npv, "eac": npv * math.log1p(net)},
    )


@drawn("closed form: the time it is serviced and overdue, at two rates")
def kept_serviced(rng):
    """A unit that fails at one rate for so long after each service and at
    another when it is overdue: its failures with the services and
    without."""
    scale = many(rng, 8, 40)  # (days, so that many fail)
    by, runs = float(rng.uniform(1.5, 3.0)), 15
    long, gap = int(rng.integers(200, 400)), int(rng.integers(30, 90))
    # (Mostly until not long before the next one.)
    lasts = float(rng.integers(gap // 2, 6 * gap // 5))
    model = surv.WeibullPH.fit(
        np.array([500.0, 1000.0, 1500.0, 125.0, 250.0, 375.0]),
        Z=np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]]),
    ).with_params([scale, 1.0, by])
    plain = surv.Exponential.from_params([1 / scale])
    start = datetime.date(2027, 1, 1)
    days = np.arange(gap, long, gap)
    ends = np.r_[days[1:], long]
    fresh = float(np.minimum(ends - days, lasts).sum())
    right = {
        "with": (fresh + math.exp(by) * (long - fresh)) / scale,
        "without": math.exp(by) * long / scale,
    }
    ask = functools.cache(
        lambda: task_value(
            Task(
                "service",
                every=Recurrence.every(
                    gap, "days", start + datetime.timedelta(gap)
                ),
                cost=1.0,
            ),
            Services(
                UnitPlan(plain, "instant", prices=Prices(replace=1.0)),
                Condition(model, fresh=[0.0], stale=[1.0], lasts=lasts),
            ),
            UsageForecast.calendar(start, start + datetime.timedelta(long)),
            unit="days",
            mc_samples=runs,
            seed=1,
        )
    )
    for side, number in right.items():
        yield Answer(
            f"task_value failures_{side}, a fitted condition",
            functools.partial(
                lambda side: ask().total[f"failures_{side}"], side
            ),
            number,
            standard_error=math.sqrt(number / runs),
        )


# -- spares -------------------------------------------------------------------


@problem("a Poisson number: https://en.wikipedia.org/wiki/Poisson_process")
def the_least_likely_numbers():
    """A unit of a constant failure rate, replaced in no time: the chance of
    each number of failures and of spares over two mean lives, down to the
    least the standard speaks of."""
    unit, mean = surv.Exponential.from_params([1e-3]), 2.0
    right = stats.poisson.pmf(np.arange(40), mean)
    right = right[: int(np.argmax(right < SMALLEST))]
    rbd = RepairableRBD(
        [("s", "unit"), ("unit", "t")], {"unit": swapped(unit)}
    )

    def given(found) -> np.ndarray:
        return np.pad(found, (0, right.size))[: right.size]

    yield Answer(
        "RepairableRBD.spares_demand probabilities, the least likely",
        lambda: given(rbd.spares_demand(2000.0)["unit"].probabilities),
        right,
    )
    yield Answer(
        "NonRepairable.counts_by_window probabilities, the least likely",
        lambda: given(
            NonRepairable(unit)
            .counts_by_window([2000.0])
            .windows[0]
            .failure_probabilities
        ),
        right,
    )


@drawn("closed forms of constant failure rates, replacements and tests")
def a_shelf_for_parts_not_alike(rng):
    """One shelf for two or three parts that fail at rates of their own, one
    of them replaced on dates or tested every so long too: the spares used in
    a lead time, at a random time and before a demand."""
    lead = 1000 * 10 ** rng.uniform(-1, 2)
    kinds = ["plain", str(rng.choice(["on dates", "tested"])), "plain"]
    kinds = kinds[: int(rng.integers(2, 4))]
    specs, often, usual, before = {}, [], [], []

    def some(n: int) -> np.ndarray:
        """Just ``n``, for certain."""
        return np.r_[np.zeros(n), 1.0]

    def between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
        size = max(a.size, b.size)
        a, b = (np.pad(x, (0, size - x.size)) for x in (a, b))
        return (1 - share) * a + share * b

    for i, kind in enumerate(kinds):
        rate = many(rng, 0.05, 3) / lead
        spec = swapped(surv.Exponential.from_params([rate]))
        fails = stats.poisson.pmf(np.arange(60), rate * lead)
        every = lead / float(rng.uniform(0.2, 4.5))
        whole, share = divmod(lead / every, 1)
        whole = int(whole)
        if kind == "plain":
            often.append(rate)
            usual.append(fails)
            before.append(fails)
        elif kind == "on dates":
            spec["preventive"] = {
                "interval": every,
                "policy": "block",
                "duration": "instant",
            }
            often.append(rate + 1 / every)
            usual.append(
                added(fails, between(some(whole), some(whole + 1), share))
            )
            at_date = 1 / every / often[-1]
            before.append(
                between(usual[-1], added(fails, some(whole)), at_date)
            )
        else:
            # Each test finds it failed with the same chance.
            spec["inspection"] = {"interval": every, "duration": "instant"}
            found = -math.expm1(-rate * every)
            few, more = (
                stats.binom.pmf(np.arange(n + 1), n, found)
                for n in (whole, whole + 1)
            )
            often.append(found / every)
            usual.append(between(few, more, share))
            before.append(few)
        specs[f"part {i}"] = spec
    names = list(specs)
    rbd = RepairableRBD(list(zip(["s", *names], [*names, "t"])), specs)
    ask = on_order_of(
        lambda: rbd.spares_stock(
            lead, stockout_probability=1e-4, parts={"shelf": names}
        )["shelf"]
    )
    at_demand = np.zeros(1)
    for i, rate in enumerate(often):
        seen = added(before[i], *usual[:i], *usual[i + 1 :])
        at_demand = np.pad(at_demand, (0, max(seen.size - at_demand.size, 0)))
        at_demand[: seen.size] += rate / sum(often) * seen
    for name, right in (
        ("on_order", added(*usual)),
        ("on_order_at_demand", at_demand),
    ):
        at = np.flatnonzero(right > SEEN)

        def given(name=name, at=at):
            those = np.asarray(getattr(ask(), name))
            return np.pad(those, (0, at.max() + 1))[at]

        yield Answer(
            f"RepairableRBD.spares_stock {name}, not alike", given, right[at]
        )


@drawn("the unit's states and the number it has used, over a round of dates")
def on_order_for_a_unit_down_at_times(rng):
    """The spares a unit uses in a lead time, one that fails at a constant
    rate, is replaced on dates (if it is up then) and is down for a while
    each time: at a random time, and before a demand."""
    every = 1000 * 10 ** rng.uniform(-1, 2)
    fails = many(rng, 0.1, 2) / every
    mends, swaps = (every * many(rng, 0.005, 0.2) for _ in range(2))
    lead = every * float(rng.uniform(0.2, 3.5))
    most = 24  # (the last stands for so many or more, and is not asked for)
    # Up, being mended and being replaced, with each number used.
    states = np.array(
        [
            [-fails, 0.0, 0.0],
            [1 / mends, -1 / mends, 0.0],
            [1 / swaps, 0.0, -1 / swaps],
        ]
    )
    used, on = np.zeros((2, 3, 3))
    used[0, 1], on[0, 2] = fails, 1.0
    one, next_ = np.eye(most + 1), np.eye(most + 1, k=1)
    next_[-1, -1] = 1.0
    rates = np.kron(one, states) + np.kron(next_, used)
    stay = np.diag([0.0, 1.0, 1.0])
    date = np.kron(one, stay) + np.kron(next_, on)
    # In the long run, just after a date.
    plain = linalg.expm((states + used) * every) @ (stay + on)
    balance = np.vstack([plain.T - np.eye(3), np.ones(3)])
    begins = np.linalg.lstsq(balance, np.r_[0.0, 0.0, 0.0, 1.0], None)[0]

    def number(start: np.ndarray, since: float) -> np.ndarray:
        """The chance of each number used in a lead time from ``start``, a
        time ``since`` after a date."""
        now, left = np.r_[start, np.zeros(3 * most)], lead
        while since + left >= every:
            now = now @ linalg.expm(rates * (every - since)) @ date
            left, since = left - (every - since), 0.0
        now = now @ linalg.expm(rates * left)
        return now.reshape(most + 1, 3).sum(1)

    turn = every * (math.ceil(lead / every) - lead / every)
    # (Points enough for work that is a two-hundredth of the time between.)
    x, w = np.polynomial.legendre.leggauss(24)
    usual, before = np.zeros(most + 1), np.zeros(most + 1)
    for a, b in ((0.0, turn), (turn, every)):
        for at, share in zip(a + (b - a) * (1 + x) / 2, w * (b - a) / 2):
            now = begins @ linalg.expm((states + used) * at)
            usual += share / every * number(now, at)
            before += share * now[0] * fails * number(np.eye(3)[1], at)
    last = begins @ linalg.expm((states + used) * every)
    before += last[0] * number(np.eye(3)[2], 0.0)
    if usual[-1] > 1e-9:
        return
    rbd = RepairableRBD(
        [("s", "unit"), ("unit", "t")],
        {
            "unit": {
                "reliability": surv.Exponential.from_params([fails]),
                "repairability": surv.Exponential.from_params([1 / mends]),
                "preventive": {
                    "interval": every,
                    "policy": "block",
                    "duration": surv.Exponential.from_params([1 / swaps]),
                },
            }
        },
    )
    ask = on_order_of(
        lambda: rbd.spares_stock(lead, stockout_probability=1e-4)["unit"]
    )
    for name, right in (
        ("on_order", usual),
        ("on_order_at_demand", before / before.sum()),
    ):
        at = np.flatnonzero(right[:most] > SEEN)

        def given(name=name, at=at):
            those = np.asarray(getattr(ask(), name))
            return np.pad(those, (0, at.max() + 1))[at]

        yield Answer(
            f"RepairableRBD.spares_stock {name}, down at times",
            given,
            right[at],
        )


@drawn("the textbook's sums (spares.Part)")
def bases_and_parts_given_by_their_figures(rng):
    """Bases and a depot that hold parts no diagram has, given by how often a
    system asks for one and how many it has: what each stock on the way is
    worth, up to one that costs just what there is to spend."""
    count, scale = int(rng.integers(1, 4)), 1000 * many(rng, 0.1, 100)
    systems = rng.integers(1, 20, count)
    bases = {f"base {i}": int(n) for i, n in enumerate(systems)}
    parts, specs = {}, {}
    for i in range(int(rng.integers(1, 3))):
        has = int(rng.integers(2, 5))
        here = float(rng.choice([0.0, rng.uniform(0.1, 0.9)]))
        part = Part(
            float(rng.integers(1, 500)),
            many(rng, 0.05, 4) / (scale * systems.sum() * has),
            has,
            has,
            scale * float(rng.uniform(0.1, 1)),
            (here,) * count,
            (scale * float(rng.uniform(0.02, 1)),) * count,
            (scale * float(rng.uniform(0.02, 0.5)),) * count,
        )
        parts[f"part {i}"] = part
        specs[f"part {i}"] = {
            "price": part.price,
            "demand_rate": part.rate * has,
            "quantity": has,
            "base_repair_fraction": here,
            "base_repair_time": part.mended[0],
            "depot_repair_time": part.depot,
            "ship_time": part.sent[0],
        }
    rbd = RepairableRBD(
        [("s", "frame"), ("frame", "t")],
        {"frame": swapped(surv.Exponential.from_params([1e-9 / scale]))},
    )
    ask = functools.partial(rbd.spares_front, bases, specs)
    front = ask(budget=6 * sum(part.price for part in parts.values()))
    point = front[int(rng.integers(len(front)))]
    said = "RepairableRBD.spares_front "
    yield Answer(
        said + "spend, all there is",
        lambda: ask(budget=point.spend)[-1].spend,
        point.spend,
        size=max(point.spend, 1.0),
    )
    late, up, owed = 0.0, np.ones(count), {}
    for name, part in parts.items():
        owed[name], _, found = part.pipelines(systems, point.depot_stock[name])
        for i, (base, pipeline) in enumerate(zip(bases, found)):
            own = point.base_stock[base][name]
            waits = np.maximum(np.arange(pipeline.size) - own, 0)
            late += float(pipeline @ waits)
            up[i] *= part.working(pipeline, own, int(systems[i]))
    yield Answer(said + "backorders, by figures", point.backorders, late)
    yield Answer(
        said + "availability, by figures",
        point.availability,
        up @ systems / systems.sum(),
    )
    yield Answer(
        said + "depot_backorders",
        [point.depot_backorders[name] for name in parts],
        list(owed.values()),
    )


# -- the calendar -------------------------------------------------------------

#: The quarters of an hour of a day.
DAY = 96


@drawn("each quarter of an hour of some months, one at a time")
def runs_known_for_some_days(rng):
    """Equipment whose runs are known for some days, and after them only how
    much it runs a day or a month, within a range: what it runs each day at
    least, at most and in between, and when it gets to a reading."""
    start, months = datetime.datetime(2027, int(rng.integers(1, 13)), 1), 3
    firsts = [start]
    for _ in range(months):
        later = firsts[-1] + datetime.timedelta(32)
        firsts.append(later.replace(day=1))
    size = (firsts[-1] - start).days
    per = str(rng.choice(["day", "month"]))
    most = float(rng.uniform(2, 7) * (1 if per == "day" else 28))
    least_, fill = most * float(rng.uniform(0.3, 1)), "pro_rata"
    if rng.random() < 0.6:
        fill = "top_up"
    amounts = np.array([(least_ + most) / 2, least_, most])
    # Known from some day to noon or before of another.
    low = int(rng.integers(0, 40)) * DAY
    high = low + int(rng.integers(1, 9)) * DAY + int(rng.integers(8, 49))
    on = np.zeros(size * DAY, bool)
    runs: List[tuple] = []
    at = low
    while True:
        begins = at + int(rng.integers(4, 60))
        stops = begins + int(rng.integers(4, 60))
        if stops > high:
            break
        on[begins:stops] = True
        runs.append((begins, stops))
        at = stops + 1

    def moment(quarter) -> datetime.datetime:
        return start + datetime.timedelta(minutes=15 * float(quarter))

    known = np.zeros(on.size, bool)
    known[low:high] = bool(runs)
    ran = np.where(known, on / 4, 0.0) * np.ones((3, 1))
    marks = np.arange(0, on.size + 1, DAY)
    if per == "month":
        marks = np.array([(first - start).days * DAY for first in firsts])
    for a, b in zip(marks, marks[1:]):
        free = ~known[a:b]
        if fill == "top_up" and not free.all():
            each = np.maximum(amounts - on[a:b].sum() / 4, 0.0)
            each = each / max(int(free.sum()), 1)
        else:
            each = amounts / (b - a)
        ran[:, a:b][:, free] = each[:, None]
    plan = DutyPlan(
        background=Rate((least_, most), per=per),
        specific=[
            Runs(
                [(moment(a), moment(b)) for a, b in runs],
                from_=moment(low),
                until=moment(high),
            )
        ]
        * bool(runs),
        fill=fill,
    )
    ask = functools.cache(
        lambda: plan.forecast(start, firsts[-1], readings={"hours": 0.0})
    )
    days = ran.reshape(3, size, DAY).sum(2)
    for name, right in zip(("usage", "low", "high"), days):
        yield Answer(
            f"UsageForecast.by_period {name}, partly known",
            functools.partial(
                lambda name: getattr(ask().by_period("day"), name)["hours"],
                name,
            ),
            right,
            size=1.0,
        )
    by = np.c_[np.zeros(3), np.cumsum(ran, axis=1)]
    reading = float(by[1, -1] * rng.uniform(0.1, 0.95))
    # It gets there first at the most it may run, and last at the least.
    for name, row in ("moment", 0), ("earliest", 2), ("latest", 1):
        k = int(np.searchsorted(by[row], reading - 1e-9))
        there = k - 1 + (reading - by[row, k - 1]) / ran[row, k - 1]
        yield Answer(
            f"UsageForecast.when {name}, partly known",
            functools.partial(
                lambda name: (
                    getattr(ask().when(hours=reading), name) - start
                ).total_seconds()
                / 900,
                name,
            ),
            there,
            size=1.0,
        )


@drawn("each day of some years looked at on its own")
def seasons_and_jobs_done_once(rng):
    """A task in a season that starts and ends on days of the year, the new
    year perhaps between them; and jobs done once, at a reading or by a date,
    some of them done already."""
    start = datetime.date(2027, 1, 1)
    days = [start + datetime.timedelta(k) for k in range(1200)]
    first, last = (days[int(k)] for k in rng.choice(365, 2, replace=False))
    every, anchor = int(rng.integers(1, 6)), int(rng.integers(6))
    a, b = ((day.month, day.day) for day in (first, last))

    def inside(day: datetime.date) -> bool:
        at = (day.month, day.day)
        return a <= at <= b if a <= b else at >= a or at <= b

    right = [
        k
        for k, day in enumerate(days)
        if k >= anchor and (k - anchor) % every == 0 and inside(day)
    ]
    rule = Recurrence.every(
        every,
        "days",
        days[anchor],
        season=Season(start=f"{first:%m-%d}", end=f"{last:%m-%d}"),
    )

    def numbers(dates, many: int) -> np.ndarray:
        found = np.array([(day - start).days for day in dates], float)
        return found if found.size == many else np.full(many, np.nan)

    yield Answer(
        "Task.due dates, in a season",
        lambda: numbers(
            Task("a task", every=rule, resets=False)
            .due(days[0], days[-1])
            .dates,
            len(right),
        ),
        right,
        size=1e-3,
    )
    # A machine that always runs: 24 hours a day from the start.
    many = int(rng.integers(2, 5))
    readings = 24.0 * np.sort(rng.choice(np.arange(30, 900), many, False)) + 6
    by = np.sort(rng.choice(np.arange(30, 900), many, replace=False))
    left = [min(int(r // 24), int(day)) for r, day in zip(readings, by)]
    begin, told = 0, {}
    if by[0] < readings[0] // 24:
        # The first was done by its date, before its reading.
        begin, left = int(by[0]) + 1, left[1:]
        told = {
            "last_done": days[int(by[0])],
            "last_done_reading": 24.0 * by[0],
        }
    task = Task(
        "a job",
        every=Usage.at(list(readings), by=[days[int(k)] for k in by]),
        **told,
    )
    usage = UsageForecast.calendar(start, days[-1], readings={"hours": 0.0})
    yield Answer(
        "Task.due count, jobs done once",
        lambda: task.due(days[begin], days[-2], usage=usage).count,
        len(left),
    )
    yield Answer(
        "Task.due done, jobs done once",
        lambda: numbers(
            task.due(days[begin], days[-2], usage=usage).done, len(left)
        ),
        left,
        size=1e-3,
    )


@problem("counted by hand")
def a_season_over_the_new_year():
    """Every day from 28 December to 2 January, twice."""
    rule = Recurrence.every(
        1, "days", "2027-01-01", season=Season(start="12-28", end="01-02")
    )
    yield Answer(
        "Task.due count, over the new year",
        lambda: Task("a round", every=rule)
        .due("2027-12-01", "2029-01-31")
        .count,
        12,
    )


@drawn("a geometric sum, and a Poisson number of failures between dates")
def for_ever_from_a_day(rng):
    """A task every so many days for ever; and a part with a constant
    failure rate that it replaces, whose new ones may be dead on arrival: put
    in on days its machine runs, and on days it does not."""
    start = datetime.date(2027, 1, 4)  # (a Monday)
    price = many(rng, 1, 1e4)
    discount = float(rng.uniform(0.01, 0.2))
    rate = math.log1p(discount) / 365.25
    first, gap = int(rng.integers(60)), round(many(rng, 5, 400))
    task = Task(
        "a task",
        every=Recurrence.every(gap, "days", start + datetime.timedelta(first)),
        cost=price,
    )
    done = math.exp(-rate * first) / -math.expm1(-rate * gap)
    ask = functools.cache(lambda: task.long_run_value(start, discount))
    said = "Task.long_run_value days apart, "
    yield Answer(said + "npv", lambda: ask().npv, price * done)
    yield Answer(said + "eac", lambda: ask().eac, price * done * rate * 365.25)
    dead = float(rng.uniform(0.01, 0.1))
    mean = many(rng, 50, 5e3)
    harm = price * many(rng, 1, 100)
    part, works = (
        NonRepairable(
            surv.Exponential.from_params([1 / mean], f0=share),
            planned_cost=price,
            unplanned_cost=harm,
        )
        for share in (dead, 0.0)
    )
    # A new part brings the dead ones before it, and a failure those too.
    put_in = price + harm * dead / (1 - dead)
    hourly = harm / mean / (1 - dead)
    always = UsageForecast.calendar(start, start + datetime.timedelta(63))

    def worth(usage, task, **more):
        return functools.cache(
            lambda: task_value(
                task,
                Replaces(part),
                usage,
                unit="hours",
                for_ever=True,
                mc_samples=20,
                seed=1,
                **more,
            )
        )

    kept = worth(always, task, discount=discount)
    yield Answer(
        "task_value with_task_for_ever, new ones dead",
        lambda: kept().total["with_task_for_ever"],
        put_in * done + 24 * hourly / rate + put_in - price,
    )
    # Every day, on a machine that stands still at weekends.
    shift = int(rng.integers(1, 15))
    weekly = DutyPlan(Shifts("mon-fri", "08:00", shift)).forecast(
        start, start + datetime.timedelta(70)
    )
    daily = Task(
        "a task", every=Recurrence.every(1, "days", start), cost=price
    )
    each = worth(weekly, daily)
    yield Answer(
        "task_value eac_for_ever, new ones dead at weekends",
        lambda: each().eac_for_ever["with_task"],
        365.25 / 7 * (7 * put_in + 5 * shift * hourly),
    )
    # Each month's own, a new part (they all work) put in as it starts.
    monthly = Task(
        "a task",
        every=Recurrence.every(1, "months", datetime.date(2027, 2, 1)),
        cost=price,
    )
    firsts = [
        datetime.date(2027 + (k // 12), k % 12 + 1, 1) for k in range(1, 25)
    ]
    hours = 24.0 * np.diff([day.toordinal() for day in firsts])
    months = functools.cache(
        lambda: failures_by_period(
            Replaces(works),
            UsageForecast.calendar(firsts[0], firsts[-1]),
            unit="hours",
            task=monthly,
            mc_samples=20,
            seed=1,
        )
    )
    yield Answer(
        "failures_by_period expected_cost, renewed on the first",
        lambda: months().expected_cost,
        price + harm / mean * hours,
    )
    worths = functools.cache(
        lambda: task_value(
            monthly,
            Replaces(works),
            UsageForecast.calendar(firsts[0], firsts[-1]),
            period="month",
            unit="hours",
        )
    )
    yield Answer(
        "task_value cost_with, renewed on the first",
        lambda: worths().cost_with,
        price + harm / mean * hours,
    )


@drawn("each run's stop and the shutdowns in it, counted one at a time")
def read_just_as_a_run_stops(rng):
    """When so many hours are reached, the last of them just as the forecast
    ends; and how often a machine starts, on days it is shut for a time."""
    start = datetime.date(2027, 3, 1)  # (a Monday)
    long = int(rng.integers(6, 16))
    runs = int(rng.integers(1, 6))
    many_ = int(rng.integers(2, 12))
    shifts = Shifts("mon-sun", "06:00", long)

    def at(day: int, hour: float) -> datetime.datetime:
        midnight = datetime.datetime.combine(start, datetime.time())
        return midnight + datetime.timedelta(day, hours=hour)

    stops = [at(k * runs - 1, 6 + long) for k in range(1, many_ + 1)]
    usage = DutyPlan(shifts).forecast(
        start, stops[-1], readings={"hours": 0.0}
    )

    def moments():
        found = usage.due(Usage(runs * long, "hours"), 0.0).moments
        found = [(m.replace(tzinfo=None) - at(0, 0)) for m in found]
        hours = np.array([m.total_seconds() / 3600 for m in found])
        return hours if hours.size == many_ else np.full(many_, np.nan)

    yield Answer(
        "UsageForecast.due moments, as runs stop",
        moments,
        [(m - at(0, 0)).total_seconds() / 3600 for m in stops],
        size=1e-3,
    )
    days = 7 * many_
    shut = np.sort(rng.choice(days, int(rng.integers(1, days)), False))
    outages, starts = [], np.ones(days)
    for day in shut:
        a = int(rng.integers(3, 6 + long))
        b = a + int(rng.integers(1, 6))
        outages.append((at(int(day), a), at(int(day), b)))
        # Shut before it starts, it starts once if at all; shut in a run, it
        # starts again unless the run is over by then.
        starts[day] = (a > 6) + (b < 6 + long)
        if b <= 6:
            starts[day] = 1
    begun = DutyPlan(shifts).forecast(
        start, start + datetime.timedelta(days), readings={"starts": 0.0}
    )
    yield Answer(
        "UsageForecast.model_time starts, just as one starts",
        lambda: begun.model_time([at(k, 6) for k in range(days)], "starts"),
        np.arange(days),
        size=1.0,
    )
    cut = DutyPlan(shifts, outages=outages).forecast(
        start, start + datetime.timedelta(days), readings={"starts": 0.0}
    )
    yield Answer(
        "UsageForecast.by_period starts, about shutdowns",
        lambda: cut.by_period("day").usage["starts"],
        starts,
        size=1.0,
    )


@drawn("each part's renewals between visits (lives.replacements), over all")
def visits_far_apart(rng):
    """The best time between visits that renew two parts, where a visit
    comes only a little cheaper than the failures it saves."""
    mean = many(rng, 1e2, 1e5)
    parts, costs = [], []
    for scale in (1.0, float(rng.uniform(1, 1.6))):
        shape = float(rng.uniform(2.3, 3.5))
        size = mean * scale / math.gamma(1 + 1 / shape)
        parts.append(Life(((1.0, "weibull", size, shape),)))
        costs.append((1.0, float(rng.uniform(3, 6))))
    visit = float(rng.uniform(0.5, 1.0))

    def cost(interval: float) -> float:
        return (
            visit
            + sum(
                planned + unplanned * replacements(life, interval)[0]
                for life, (planned, unplanned) in zip(parts, costs)
            )
        ) / interval

    light, deep = (
        NonRepairable(life.model(), planned_cost=c, unplanned_cost=u)
        for life, (c, u) in zip(parts, costs)
    )
    at, found = least(cost, 0.1 * mean, 8 * mean, points=60, thirds=8)
    never = sum(u / life.mean for life, (_, u) in zip(parts, costs))
    yield Answer(
        "layered_cost_rate far apart",
        lambda: layered_cost_rate(light, deep, at, 1, visit_cost=visit),
        found,
    )

    def chosen():
        plan = optimal_layered_visits(
            light, deep, visit_cost=visit, max_ratio=1
        )
        return never if math.isinf(plan.interval) else cost(plan.interval)

    yield Answer("optimal_layered_visits far apart", chosen, min(found, never))


@drawn("the textbook's cost to go, by the incomplete gamma function")
def when_now_is_cheap(rng):
    """The age from which replacing a part now is worth it, where now is
    cheaper than its planned replacement later."""
    shape = float(rng.uniform(1.5, 5))
    scale = many(rng, 1e2, 1e5)
    planned, unplanned = 1.0, many(rng, 4, 200)
    life = stats.weibull_min(shape, scale=scale)

    def ran(age: float) -> float:
        """The mean time run up to an age."""
        area = special.gammainc(1 / shape, (age / scale) ** shape)
        return scale * math.gamma(1 + 1 / shape) * float(area)

    def rate(age: float) -> float:
        failed = float(life.cdf(age))
        return (planned + (unplanned - planned) * failed) / ran(age)

    best, value = least(rate, 1e-3 * scale, 5 * scale)

    def ahead(age: float) -> float:
        """What keeping one so old until the best age costs, less its time
        at the best policy's cost."""
        alive = float(life.sf(age))
        failed = 1 - float(life.sf(best)) / alive
        lasts = (ran(best) - ran(age)) / alive
        return planned + (unplanned - planned) * failed - value * lasts

    now = planned * float(rng.uniform(0.2, 0.9))
    age = brentq(lambda age: ahead(age) - now, 0.0, best, xtol=1e-9 * scale)
    part = NonRepairable(
        surv.Weibull.from_params([scale, shape]),
        planned_cost=planned,
        unplanned_cost=unplanned,
    )
    found = functools.cache(
        lambda: part.optimal_next_replacement(age, now_cost=now)
    )
    yield Answer(
        "NonRepairable.optimal_next_replacement planned, now cheap",
        lambda: found().choices[1].cost,
        now,
    )
    yield Answer(
        "NonRepairable.optimal_next_replacement break_even_age, now cheap",
        lambda: ahead(found().choices[1].break_even_age),
        now,
    )


@drawn("the cost rate by its closed form, over a run of intervals")
def overhauled_as_failures_quicken(rng):
    """When to overhaul a unit mended as it was, whose failures come faster by
    the same share each year (Cox and Lewis's process). (numpy's own word of
    an overflow in the search is no warning of the answer: a check that takes
    it for one never holds the answer to the standard.)"""
    start = many(rng, 1e-5, 1e-2)
    faster = start * many(rng, 0.03, 30)
    mend = many(rng, 1, 1e5)
    overhaul = mend * many(rng, 1.1, 1e3)
    unit = Repairable(CoxLewis.from_params([math.log(start), faster]))
    unit.set_repair_and_overhaul_costs(cr=mend, co=overhaul)

    def rate(every: float) -> float:
        failures = start * math.expm1(faster * every) / faster
        return (mend * failures + overhaul) / every

    def policy():
        with np.errstate(over="ignore"):
            return unit.optimal_overhaul_policy()

    _, right = least(rate, 1e-4 / faster, 60 / faster, points=200)
    said = "Repairable.optimal_overhaul_policy quickening, "
    yield Answer(said + "cost_rate", lambda: policy().cost_rate, right)
    yield Answer(said + "interval", lambda: rate(policy().interval), right)


@drawn("a round of the roster discounted hour by hour, as a geometric sum")
def for_ever_on_a_roster(rng):
    """What a part's failures, at a constant rate, come to for ever in today's
    money on a machine that runs so many days and stands as many."""
    start = datetime.date(2027, 1, 1)
    on, off = int(rng.integers(1, 29)), int(rng.integers(1, 29))
    hours = int(rng.integers(4, 21))
    discount = float(rng.uniform(0.01, 0.2))
    rate = math.log1p(discount) / 8766
    mean, harm = many(rng, 50, 5e3), many(rng, 1, 1e5)
    days = int(rng.integers(100, 800))
    usage = DutyPlan(
        Roster((on, off), start, "01:00", f"{1 + hours:02d}:00")
    ).forecast(start, start + datetime.timedelta(days))
    begun = 1 + 24 * np.arange(on)
    a_round = np.exp(-rate * begun).sum() * -math.expm1(-rate * hours) / rate
    worth = harm / mean * a_round / -math.expm1(-rate * 24 * (on + off))
    part = NonRepairable(
        surv.Exponential.from_params([1 / mean]), unplanned_cost=harm
    )
    yield Answer(
        "failures_by_period total.npv_for_ever, on a roster",
        lambda: failures_by_period(
            part,
            usage,
            "year",
            unit="hours",
            discount=discount,
            for_ever=True,
            mc_samples=20,
            seed=1,
        ).total["npv_for_ever"],
        worth,
    )


@problem("by hand, from the rule the package states: the earlier on a tie")
def as_near_one_stop_as_another():
    """A job that joins a list of stops, due as many days after one of them
    as before the next: twice, and once with no stop in reach."""
    stops = ["2027-03-05", "2027-03-15", "2027-06-08", "2027-06-20"]
    strategy = Strategy(
        [
            Package("Stops", every=Recurrence.on(stops)),
            Package(
                "Job",
                every=Recurrence.on(
                    ["2027-03-10", "2027-06-14", "2027-09-01"]
                ),
                tasks=[PackageTask("a task", cost=10.0)],
                window=(6, 6),
                joins="Stops",
            ),
        ]
    )

    def dates():
        visits = strategy.visits("2027-01-01", "2027-12-31").visits["Job"]
        return [visit.date.toordinal() for visit in visits]

    right = ("2027-03-05", "2027-06-08", "2027-09-01")
    yield Answer(
        "Strategy.visits dates, joined on a tie",
        dates,
        [datetime.date.fromisoformat(day).toordinal() for day in right],
        size=1e-3,
    )


@drawn("one renewal's discounted cost by Gauss's rule, as a geometric sum")
def run_on_after_the_last_stop(rng):
    """A part that may be replaced at a few stops, and after them runs to
    failure for ever: what a year of that costs, in today's money."""
    shape = float(rng.uniform(1.2, 6))
    scale = many(rng, 100, 2000)
    failure = many(rng, 10, 1e5)
    discount = float(rng.uniform(0.01, 0.2))
    rate = math.log1p(discount) / 365.25
    # Its age as it fails, by its hazard, which is a unit exponential.
    at, weight = np.polynomial.legendre.leggauss(400)
    chance = (at + 1) / 2
    ages = scale * (-np.log1p(-(chance**2))) ** (1 / shape)
    worth = float(np.sum(weight * chance * np.exp(-rate * ages)))
    right = failure * worth / (1 - worth) * rate * 365.25
    part = NonRepairable(
        surv.Weibull.from_params([scale, shape]),
        planned_cost=0.9 * failure,
        unplanned_cost=failure,
        opportunity_cost=failure * float(rng.uniform(0.01, 0.5)),
    )
    start = datetime.date(2027, 1, 1)
    days = rng.choice(np.arange(10, 1000), int(rng.integers(1, 4)), False)
    site = Opportunities(
        [
            Opportunity(
                "stop",
                dates=[
                    str(start + datetime.timedelta(int(day)))
                    for day in np.sort(days)
                ],
            )
        ],
        any_day=False,
    )
    asked = {"now": str(start), "unit": "days", "discount": discount}
    said = "NonRepairable."
    yield Answer(
        said + "optimal_opportunity_policy eac, after the last stop",
        lambda: part.optimal_opportunity_policy(site, **asked).cost,
        right,
    )
    yield Answer(
        said + "opportunity_policy_cost eac, after the last stop",
        lambda: part.opportunity_policy_cost(
            site, {"stop": 0.0}, **asked
        ).cost,
        right,
    )


@drawn("closed forms of a constant failure rate, a running day at a time")
def stops_for_a_part_that_does_not_wear(rng):
    """Stops on given dates and a part with a constant failure rate, run on
    weekdays: replaced at each of them until it is given up; what waiting for
    each comes to, where replacing it never pays; and what one that wears out
    all at once costs up to the last, replaced at each of them."""
    start = datetime.date(2027, 1, 4)  # (a Monday)
    discount = float(rng.uniform(0.05, 0.2))
    rate = math.log1p(discount) / 365.25
    failure = many(rng, 10, 1e5)
    price = failure * float(rng.uniform(0.1, 0.5))
    gaps = rng.integers(300, 400, 3)
    days = np.cumsum(gaps).tolist()
    end = days[-1] + int(rng.integers(30, 300))
    a_day = many(rng, 3e-4, 5e-3)

    def date(day: int) -> str:
        return str(start + datetime.timedelta(int(day)))

    def a_part(life) -> NonRepairable:
        return NonRepairable(
            life,
            planned_cost=0.99 * failure,
            unplanned_cost=failure,
            opportunity_cost=price,
        )

    site = Opportunities(
        [Opportunity("stop", dates=[date(day) for day in days])],
        any_day=False,
    )
    long = int(rng.integers(6, 17))
    runs = np.arange(end)
    runs = runs[runs % 7 < 5] + 7 / 24
    worth = np.exp(-rate * runs).sum()
    worth *= -math.expm1(-rate * long / 24) / (rate * long / 24)
    said = "NonRepairable."
    yield Answer(
        said + "opportunity_policy_cost on weekdays",
        lambda: (
            a_part(surv.Exponential.from_params([a_day / long]))
            .opportunity_policy_cost(
                site,
                {"stop": 0.0},
                plan=DutyPlan(
                    Shifts("mon-fri", "07:00", f"{7 + long:02d}:00")
                ),
                now=date(0),
                horizon=date(end),
                discount=discount,
            )
            .cost
        ),
        price * np.exp(-rate * np.array(days)).sum() + failure * a_day * worth,
    )
    asked = {"now": date(0), "unit": "days"}

    def waiting():
        part = a_part(surv.Exponential.from_params([a_day]))
        policy = part.optimal_opportunity_policy(
            site, discount=discount, **asked
        )
        found = part.optimal_next_replacement(
            0.0, site=site, policy=policy
        ).options
        return [option.cost for option in found if option.kind == "shut"]

    # What it costs as it waits is what any part costs, whatever its age.
    yield Answer(
        said + "optimal_next_replacement at stops, not wearing",
        waiting,
        price * np.exp(-(a_day + rate) * np.array(days[:2])),
        size=price,
    )
    # A life long enough for the longest wait, but not for two of them: it is
    # replaced at every stop.
    shape = float(rng.uniform(20, 30))
    scale = 1.4 * float(gaps.max())
    wears = a_part(surv.Weibull.from_params([scale, shape]))
    cost = Stops(
        Life(((1.0, "weibull", scale, shape),)),
        tuple(days[:-1]),
        days[-1],
        failure,
        price,
        0.0,
    ).cost(True)
    yield Answer(
        said + "optimal_opportunity_policy dated_cost",
        lambda: wears.optimal_opportunity_policy(site, **asked).dated_cost,
        cost + price,
    )


# -- what comes with a policy -------------------------------------------------


@drawn("each price from its words, and each stop long enough counted")
def a_job_s_prices_at_stops(rng):
    """What a job costs at a stop, on another day and at a failure, by how
    long the plant is down for it; and which stops it fits in."""
    job, broken = many(rng, 0.5, 50), many(rng, 1, 200)
    parts, repairs, lost = (many(rng, 10, 1e5) for _ in range(3))
    lasts = [job * many(rng, 0.2, 5) for _ in range(3)]
    site = Opportunities(
        [
            Opportunity(f"stop {i}", period=float(i + 7), duration=last)
            for i, last in enumerate(lasts)
        ]
    )
    ask = functools.cache(
        lambda: NonRepairable.opportunity_prices(
            site,
            replacement_cost=parts,
            replacement_duration=job,
            failure_cost=repairs,
            failure_duration=broken,
            downtime_cost=lost,
        )
    )
    said = "NonRepairable.opportunity_prices "
    yield Answer(
        said + "price",
        lambda: [
            row.price if row.used else 0.0
            for row in ask().rows
            if row.kind != "failure"
        ],
        [
            *(parts if last >= job else 0.0 for last in lasts),
            parts + lost * job,
        ],
    )
    yield from fields(
        said.strip(),
        ask,
        {
            "planned_cost": parts + lost * job,
            "unplanned_cost": repairs + lost * broken,
            "opportunity_cost": parts,
        },
    )


@drawn("the renewal cycle, a stop falling evenly in the months' lengths")
def stops_spread_within_their_gaps(rng):
    """A part replaced at a stop on one day of every month, or every few,
    each stop taken as falling evenly within its usual gaps, from the best
    age or from a given one."""
    day, every = int(rng.integers(1, 29)), int(rng.integers(1, 5))
    first = datetime.date(2027, 1, 1)
    starts = [
        datetime.date(2000 + k // 12, k % 12 + 1, day).toordinal()
        for k in range(0, 4800 + every, every)
    ]
    gaps = np.diff(starts).astype(float)
    life = a_wearing_life(rng, many(rng, 100, 3000))
    failure = float(10 ** rng.uniform(1, 5))
    price = failure * many(rng, 1e-3, 0.9)
    ends = np.r_[0.0, np.unique(gaps)]
    # The chance of a wait as long as each stretch of the gaps' lengths.
    waits = [float(np.mean(gaps > low + 0.5)) for low in ends[:-1]]
    waits = np.array(waits) / gaps.mean()

    def cost(age: float) -> float:
        """What a year costs, replaced at the first stop from an age on."""
        served, planned, left = life.time_to(age), 0.0, 1.0
        for low, high, wait in zip(ends, ends[1:], waits):
            lasted = summed(
                life.lasts,
                np.unique(np.r_[age + low, life.offset, age + high]).clip(
                    age + low, age + high
                ),
            ).sum()
            planned += wait * lasted
            # (Those still waiting fall evenly from ``left``.)
            half, x = (high - low) / 2, GAUSS[0]
            at = age + low + half * (1 + x)
            waiting = left - wait * half * (1 + x)
            served += half * float(GAUSS[1] @ (waiting * life.lasts(at)))
            left -= wait * (high - low)
        return (price * planned + failure * (1 - planned)) / served * YEAR

    part = NonRepairable(
        life.model(),
        planned_cost=0.95 * failure,
        unplanned_cost=failure,
        opportunity_cost=price,
    )
    site = Opportunities(
        [
            Opportunity(
                "stop", Recurrence.monthly(day=day, every=every, anchor=first)
            )
        ],
        any_day=False,
    )
    asked = {"now": "2027-01-01", "unit": "days", "method": "averaged"}
    age = life.mean * float(rng.uniform(0.05, 2))
    yield Answer(
        "NonRepairable.opportunity_policy_cost averaged",
        lambda: part.opportunity_policy_cost(
            site, {"stop": age}, **asked
        ).cost,
        cost(age),
    )
    best = least(cost, 1e-3 * life.mean, life.ends, points=60, thirds=30)[1]
    best = min(best, cost(0.0), failure / life.mean * YEAR)
    yield Answer(
        "NonRepairable.optimal_opportunity_policy averaged",
        lambda: part.optimal_opportunity_policy(site, **asked).cost,
        best,
    )


@drawn("a chain over where between two stops each part is put in (lives)")
def stops_by_use(rng):
    """A part on a machine that is stopped every so many km, and runs so many
    a day: what a year costs, and at how many of the stops it is replaced."""
    life = a_wearing_life(rng, many(rng, 1e3, 1e5))
    # (A narrow one takes many rounds to settle, and one with a long tail
    # many ages: up to a minute.)
    while life.spread < 0.25 or life.ends > 12 * life.mean:
        life = a_wearing_life(rng, many(rng, 1e3, 1e5))
    low, high = (0.7, 1.5) if rng.random() < 0.7 else (0.2, 0.7)
    gap = float(round(life.mean * many(rng, low, high)))
    if life.offset:
        life = Life(life.modes, max(round(8 * life.offset / gap), 1) * gap / 8)
    a_day = many(rng, 1, 500)
    failure = float(10 ** rng.uniform(1, 5))
    price = failure * many(rng, 1e-3, 0.9)
    # (Replaced at every other stop, the two take turns for as long.)
    age = (float(rng.integers(0, 8)) + 0.5) * gap / 8

    def work(paid, broken, n):
        return on_shuts(life, gap, [(0.0, age, paid)], broken, 0.0, None, n)

    def right(paid, broken) -> float:
        found = halved(
            functools.partial(work, paid, broken), 16, agree=1e-4, most=5
        )
        return float(found)

    part = NonRepairable(
        life.model(),
        planned_cost=0.95 * failure,
        unplanned_cost=failure,
        opportunity_cost=price,
    )
    site = Opportunities(
        [Opportunity("stop", every=Usage(gap, "km"))], any_day=False
    )
    yield Answer(
        "NonRepairable.opportunity_policy_cost by use",
        lambda: (
            unless_too_long(
                functools.partial(
                    part.opportunity_policy_cost,
                    site,
                    {"stop": age},
                    plan=DutyPlan(Rate(a_day, "day", "km")),
                    now="2027-01-01",
                    readings={"km": 0.0},
                    unit="km",
                )
            ).cost
        ),
        right(price, failure) * a_day * YEAR,
    )

    # The same stops in the part's own time, and the policy that is best. (Of
    # more stops in a life, one replaced at every other of them takes many
    # rounds to settle, and the package says so.)
    if gap < 0.7 * life.mean:
        return

    def policy():
        return part.optimal_opportunity_policy(
            Opportunities([Opportunity("stop", period=gap)], any_day=False)
        )

    def from_age() -> float:
        (_, _, threshold, _), *_ = policy().schedule(until=gap)
        return threshold

    def often(threshold: float) -> float:
        """At how many of the stops one is replaced from an age on (read on
        a line between two cells: a part is put in evenly through one)."""

        def of(cells: int, n: int = 256) -> float:
            at = (cells - 0.25) * gap / n if cells else 0.0
            return gap * on_shuts(
                life, gap, [(0.0, at, 1.0)], 0.0, 0.0, None, n
            )

        low = int(threshold * 256 / gap)
        share = threshold * 256 / gap - low
        if share and low % 256 == 0:
            # (Just past a whole number of gaps, no part put in at a stop is
            # old enough at one that the ages just short of it replace.)
            low, share = low + 1, share - 1.0
        return float((1 - share) * of(low) + share * of(low + 1))

    at = from_age()
    if math.isfinite(at):
        yield Answer(
            "CalendarPolicy.schedule chance",
            lambda: policy().schedule(until=gap)[0][3],
            often(at),
            # (An age on a grid of steps is one step or the next.)
            size=1.0,
        )
        now, old = many(rng, 0.01, 5) * gap, many(rng, 0.01, 2) * gap
        first = math.ceil(now / gap)
        while old + first * gap - now < at:
            first += 1
        yield Answer(
            "CalendarPolicy.next_replacement time",
            lambda: policy().next_replacement(old, now).time,
            first * gap,
        )


@drawn("each model's own answer, and its share of the draws")
def how_sure_a_policy_is(rng):
    """How far the best age, or time between tests or overhauls, may go over
    a list of models: each draw one of them, asked the same."""
    draws, count = 200, int(rng.integers(2, 6))
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    kind = str(rng.choice(["age", "tests"]))
    if kind == "age":
        planned, unplanned = prices(rng)
        lives = [
            a_wearing_life(rng, mean * many(rng, 0.5, 2)) for _ in range(count)
        ]
        right = [
            min(
                least_eac(life, planned, unplanned, 0.0)[1],
                eac(life, planned, unplanned, 0.0, math.inf),
            )
            for life in lives
        ]
        said, field = "NonRepairable.optimal_replacement_policy", "cost_rate"
        part = NonRepairable(
            lives[0].model(), planned_cost=planned, unplanned_cost=unplanned
        )
        ask = functools.partial(
            part.optimal_replacement_policy,
            uncertainty=[life.model() for life in lives],
        )
    else:
        # The longest interval whose share of the time failed is a limit.
        limit = many(rng, 1e-4, 0.2)
        x = brentq(lambda x: 1 + math.expm1(-x) / x - limit, 1e-9, 50)
        rates = [1 / (mean * many(rng, 0.5, 2)) for _ in range(count)]
        right = [x / rate for rate in rates]
        said, field = "optimal_failure_finding_interval", "interval"
        ask = functools.partial(
            optimal_failure_finding_interval,
            NonRepairable(surv.Exponential.from_params([rates[0]])),
            target_unavailability=limit,
            uncertainty=[surv.Exponential.from_params([r]) for r in rates],
        )
    found = functools.cache(
        lambda: ask(n_draws=draws, seed=1).uncertainty[field]
    )

    def nearest():
        """Each draw's answer, less how far it is from a model's own."""
        some = np.asarray(found().samples)[:, None]
        apart = np.abs(some / np.array(right) - 1).min(axis=1)
        return 1.0 + float(apart.max())

    yield Answer(f"{said} uncertainty, each draw", nearest, 1.0)
    yield Answer(
        f"{said} uncertainty, mean",
        lambda: float(np.mean(found().samples)),
        float(np.mean(right)),
        standard_error=max(np.std(right) / math.sqrt(draws), 1e-3 * right[0]),
    )


@drawn("the counts between two stops (lives.on_dates), and their spread")
def windows_played(rng):
    """What each of two windows costs, simulated: run to failure, or replaced
    at every stop."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_wearing_life(rng, mean)
    step = mean * many(rng, 0.03, 0.3)
    if life.offset:
        life = Life(life.modes, max(1, round(life.offset / step)) * step)
    gap = int(rng.integers(2, 9))
    ends = np.sort(rng.choice(np.arange(1, 25), 2, replace=False)) * step
    planned, failure = many(rng, 1, 100), many(rng, 100, 1e4)
    runs = 400
    part = NonRepairable(
        life.model(),
        planned_cost=planned,
        unplanned_cost=failure,
        opportunity_cost=0.0,
    )
    dates, asked = [], {}
    if rng.random() < 0.7:
        # (Free, so that it is worth it at whatever age.)
        dates = [k * gap * step for k in range(1, 25 // gap + 1)]
        asked["calendar"] = part.optimal_opportunity_policy(
            Opportunities(
                [Opportunity("stop", period=gap * step)], any_day=False
            )
        )
    ask = functools.cache(
        lambda: part.cost_by_window(
            ends, method="simulate", mc_samples=runs, seed=1, **asked
        )
    )
    for k, (low, high) in enumerate(((0.0, ends[0]), tuple(ends))):
        table = on_dates(life, dates, low, high, unit=step)
        number, _ = np.indices(table.shape)
        cost = failure * number
        right = float((table * cost).sum())
        varies = float((table * (cost - right) ** 2).sum())
        yield Answer(
            "NonRepairable.cost_by_window mean, simulated",
            functools.partial(lambda k: ask().mean[k], k),
            right,
            standard_error=math.sqrt(varies / runs) + failure / runs,
        )


@drawn("a stop is so long, every so often")
def a_site_s_stops_on_a_diagram(rng):
    """How much of the time a line is down that is held off line at a site's
    stops, and mended in no time when it fails."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    period = mean * many(rng, 0.05, 5)
    long = period * many(rng, 1e-3, 0.3)
    rbd = RepairableRBD(
        [("s", "unit"), ("unit", "t")],
        {
            "unit": {
                "reliability": surv.Exponential.from_params([1 / mean]),
                "repairability": "instant",
            }
        },
        shutdowns=Opportunities(
            [Opportunity("stop", period=period, duration=long)]
        ),
    )
    yield Answer(
        "RepairableRBD.mean_unavailability at a site's stops",
        rbd.mean_unavailability,
        long / period,
    )


@drawn("closed form: a steady amount discounted over one long period")
def earned_over_a_long_period(rng):
    """A unit that has not failed yet, against its plan: what it has earned
    over years, in the money of the start."""
    rate = math.log1p(float(rng.uniform(0.03, 0.2))) / 8766
    now = 8766 * many(rng, 1, 20)
    earns = many(rng, 0.1, 100)
    plan = UnitPlan(
        surv.Exponential.from_params([1 / (now * many(rng, 0.2, 5))]),
        "instant",
        prices=Prices(replace=many(rng, 1, 1e4)),
    )
    log = Timeline.from_outages([], now)
    yield Answer(
        "UnitPlan.plan_vs_actual actual_so_far, over years",
        lambda: (
            plan.plan_vs_actual(
                log,
                now,
                now * 1.5,
                periods=[now, now * 1.5],
                discount_rate=rate,
                value_rate=earns,
            ).actual_so_far
        ),
        earns * -math.expm1(-rate * now) / rate,
    )
