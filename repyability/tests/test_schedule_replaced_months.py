"""How many parts still fail, month by month, between the services that
replace them, and how sure that is (UC-105 of
``repyability/schedule/README.md``): ``failures_by_period`` with
``Replaces`` and a task, and in model time ``replace_at=``.

Checked against the closed form of a part that fails at its second wear
event, month by month; against simulations of the plan written out here;
against ``task_value``'s expected numbers and present values; and, for
replacements evenly apart, against ``every=``.
"""

import json
import math
from datetime import date

import numpy as np
import pytest
import surpyval as surv

from repyability import InspectionRounds, NonRepairable
from repyability.schedule import (
    DutyPlan,
    Recurrence,
    Replaces,
    Shifts,
    Task,
    Usage,
    UsageForecast,
    failures_by_period,
    task_value,
)

EVENTS = 1 / 3_000.0  # wear events an hour; the seal fails at the second
NEW, FAILED = 600.0, 4_800.0
START, END = date(2026, 11, 16), date(2029, 11, 16)
AGE = 1_520.0
SERVICES = [
    date(2027, 1, 4),
    date(2027, 7, 5),
    date(2028, 1, 3),
    date(2028, 7, 3),
    date(2029, 1, 1),
    date(2029, 7, 2),
]


def seal(life=None, **costs):
    costs.setdefault("planned_cost", NEW)
    costs.setdefault("unplanned_cost", FAILED)
    if life is None:
        life = surv.Gamma.from_params([2.0, EVENTS])
    return NonRepairable(life, **costs)


def service(rule=None, **options):
    rule = rule or Recurrence.monthly(
        weekday="Mon", nth=1, every=6, anchor="2027-01-01"
    )
    return Task("6-monthly service", every=rule, **options)


def weekdays():
    return DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))


@pytest.fixture(scope="module")
def pump():
    return weekdays().forecast(START.isoformat(), END.isoformat())


# -- by hand ------------------------------------------------------------------


def hours(a, b):
    """The pump's running hours from one date to another."""
    return 16.0 * float(np.busday_count(a, b))


def one_event(before, ran):
    """The chance a seal has had one wear event since new, ``ran`` hours
    after it had with chance ``before`` (else none): each event takes it
    from one to the other, a failure renewing it."""
    return 0.5 + (before - 0.5) * math.exp(-2.0 * EVENTS * ran)


def failures_in(before, ran, n=12):
    """The chance of each number of failures in ``ran`` hours: every second
    event of a Poisson count, from none so far or from one."""
    m = EVENTS * ran
    k = np.array(
        [m**i * math.exp(-m) / math.factorial(i) for i in range(2 * n)]
    )
    from_none = k[0::2] + k[1::2]
    from_one = k[0::2] + np.r_[0.0, k[1:-1:2]]
    return before * from_one + (1.0 - before) * from_none


def between(a, b):
    """The chance of each number of failures from one date to another."""
    past = [d for d in SERVICES if d < a]
    if past:
        before = one_event(0.0, hours(past[-1], a))
    else:
        worn = EVENTS * AGE
        before = one_event(worn / (1.0 + worn), hours(START, a))
    out, at = np.ones(1), a
    for d in [d for d in SERVICES if a <= d < b] + [b]:
        out = np.convolve(out, failures_in(before, hours(at, d)))[:12]
        before, at = 0.0, d
    return out


def months():
    firsts = [
        date(y, m, 1)
        for y in range(START.year, END.year + 1)
        for m in range(1, 13)
        if START < date(y, m, 1) < END
    ]
    edges = [START, *firsts, END]
    return list(zip(edges, edges[1:]))


def expected(chances):
    return float(np.arange(len(chances)) @ chances)


def percentile(chances, q):
    return int(np.searchsorted(np.cumsum(chances), q - 1e-12))


def test_uc105_the_seals_between_the_services(pump):
    got = failures_by_period(Replaces(seal()), pump, task=service(), age=AGE)
    assert (got.policy, got.method) == ("block replacement", "numerical")
    month = {start.date(): k for k, start in enumerate(got.starts)}
    by_hand = [between(a, b) for a, b in months()]
    assert [start.date() for start in got.starts] == [a for a, _ in months()]
    # A month's failures climb to the next service, then start again.
    for day, failures in (
        (START, 0.0203),
        (date(2026, 12, 1), 0.0455),
        (date(2027, 1, 1), 0.0074),
        (date(2027, 2, 1), 0.0145),
        (date(2027, 6, 1), 0.0418),
        (date(2027, 7, 1), 0.0093),
    ):
        k = month[day]
        assert round(expected(by_hand[k]), 4) == failures
        assert round(float(got.expected_failures[k]), 4) == failures
    np.testing.assert_allclose(
        got.expected_failures, [expected(p) for p in by_hand], atol=1e-8
    )
    np.testing.assert_allclose(
        got.probability_in_period, [1.0 - p[0] for p in by_hand], atol=1e-8
    )
    # The service's seals are certain.
    seals = np.array([sum(a <= d < b for d in SERVICES) for a, b in months()])
    np.testing.assert_allclose(got.expected_planned, seals, rtol=1e-12)
    np.testing.assert_array_equal(got.planned_low, seals)
    np.testing.assert_array_equal(got.planned_high, seals)
    for q, end in ((0.05, "low"), (0.95, "high")):
        failures = np.array([percentile(p, q) for p in by_hand])
        np.testing.assert_array_equal(
            getattr(got, f"failures_{end}"), failures
        )
        np.testing.assert_array_equal(
            getattr(got, f"replacements_{end}"), seals + failures
        )
        np.testing.assert_allclose(
            getattr(got, f"cost_{end}"), NEW * seals + FAILED * failures
        )
    january = month[date(2027, 1, 1)]
    assert got.expected_cost[january] == pytest.approx(635.36, abs=0.005)
    # The three years': 560 h, five stretches of 2,080 h, and 1,584 h.
    whole = between(START, END)
    assert np.round(whole[:4], 4).tolist() == [0.3653, 0.3846, 0.1844, 0.0535]
    total = got.total
    np.testing.assert_allclose(
        total["failure_probabilities"][:6], whole[:6], atol=1e-8
    )
    assert round(total["expected_failures"], 5) == 0.96451
    assert (total["failures_low"], total["failures_high"]) == (0.0, 3.0)
    assert (total["replacements_low"], total["replacements_high"]) == (6, 9)
    assert total["expected_cost"] == pytest.approx(8_229.63, abs=0.01)
    assert (total["cost_low"], total["cost_high"]) == (3_600.0, 18_000.0)
    assert total["expected_planned"] == pytest.approx(6.0, rel=1e-12)
    # The chance of a failure by each month's end, exactly.
    none = np.array([between(START, b)[0] for _, b in months()])
    np.testing.assert_allclose(got.probability, 1.0 - none, rtol=1e-12)
    assert total["probability"] == got.probability[-1]
    # Without the service, twice the failures.
    alone = failures_by_period(seal(), pump, age=AGE)
    assert round(alone.total["expected_failures"], 5) == 2.00883
    assert "work_by_period adds up too" in " ".join(got.notes)
    json.dumps(got.to_dict())


# -- against a simulation -----------------------------------------------------


def play(life, age, services, window, runs, seed):
    """The plan itself, simulated: ``(run, time)`` of every failure in the
    window. ``life`` gives a failure time from an exponential one, and back."""
    rng = np.random.default_rng(seed)
    events = []
    starts = [0.0, *services]
    for k, (a, b) in enumerate(zip(starts, [*services, window])):
        run = np.arange(runs)
        old = life[1](age) if k == 0 else 0.0
        at = a + life[0](old + rng.exponential(size=runs))
        at -= age if k == 0 else 0.0
        while run.size:
            run, at = run[at < b], at[at < b]
            events.append((run, at))
            at = at + life[0](rng.exponential(size=run.size))
    return [np.concatenate(x) for x in zip(*events)]


@pytest.mark.parametrize(
    "scale, shape, age, services",
    [
        # Uneven services of a part that wears, one near a window's end; a
        # life that wears in, new; one replaced at once, and twice together.
        (900.0, 3.0, 500.0, [140.0, 390.0, 1_000.0, 1_010.0]),
        (300.0, 0.8, 0.0, [100.0, 700.0]),
        (400.0, 2.0, 350.0, [0.0, 600.0, 600.0]),
    ],
)
def test_a_wearing_part_against_a_simulation(scale, shape, age, services):
    runs, window = 200_000, 1_250.0
    run, at = play(
        (
            lambda e: scale * e ** (1.0 / shape),
            lambda t: (t / scale) ** shape,
        ),
        age,
        services,
        window,
        runs,
        seed=105,
    )
    part = seal(surv.Weibull.from_params([scale, shape]))
    edges = np.array([0.0, 200.0, 600.0, 1_005.0, window])
    asked = {"age": age, "replace_at": services}
    exact = part.cost_by_window(edges[1:], **asked)
    drawn = part.cost_by_window(
        edges[1:], method="simulate", mc_samples=runs, seed=106, **asked
    )
    assert exact.policy == drawn.policy == "block replacement"
    assert exact.precision < 1e-5
    spans = [*zip(edges, edges[1:]), (0.0, window)]
    for (a, b), w, d in zip(
        spans, [*exact.windows, exact.total], [*drawn.windows, drawn.total]
    ):
        count = np.bincount(run[(at >= a) & (at < b)], minlength=runs)
        chance, ours, shares = np.zeros((3, 80))
        for wide, given in (
            (chance, w.failure_probabilities),
            (ours, d.failure_probabilities),
            (shares, np.bincount(count) / runs),
        ):
            wide[: len(given)] = given
        error = np.sqrt(np.maximum(chance * (1.0 - chance), 1e-9) / runs)
        often = chance > 1e-4
        assert np.all(np.abs(shares - chance)[often] < 4.5 * error[often])
        assert np.all(np.abs(ours - chance)[often] < 4.5 * error[often])
        # A replacement at a window's end is in the next.
        inside = sum(a <= t < b for t in services)
        assert w.expected_planned == pytest.approx(inside, rel=1e-12)
        assert np.flatnonzero(d.planned_probabilities).tolist() == [inside]


# -- against the replacements evenly apart ------------------------------------


@pytest.mark.parametrize("age, since", [(400.0, 0.0), (900.0, 620.0)])
def test_times_evenly_apart_are_every(age, since):
    part = seal(surv.Weibull.from_params([1_100.0, 2.5]))
    ends, every = [500.0, 780.0, 2_000.0], 700.0
    times = np.arange(every - since, 2_000.0, every)
    even = {"every": every, "resets": False, "since_renewal": since}
    for how in ({}, {"method": "simulate", "mc_samples": 2_000, "seed": 9}):
        by_every = part.cost_by_window(ends, age=age, **even, **how)
        by_times = part.cost_by_window(ends, age=age, replace_at=times, **how)
        for a, b in zip(
            [*by_every.windows, by_every.total],
            [*by_times.windows, by_times.total],
        ):
            np.testing.assert_allclose(
                a.probabilities, b.probabilities, rtol=0, atol=1e-12
            )
            assert a.mean == pytest.approx(b.mean, rel=1e-9)
        one = part.cost_distribution(780.0, age=age, replace_at=times, **how)
        assert one.policy == "block replacement" and one.every is None
        same = part.cost_distribution(780.0, age=age, **even, **how)
        assert one.mean == pytest.approx(same.mean, rel=1e-9)


def test_no_times_are_run_to_failure():
    part = seal(surv.Weibull.from_params([1_100.0, 2.5]))
    alone = part.cost_by_window([500.0, 2_000.0], age=400.0)
    never = part.cost_by_window([500.0, 2_000.0], age=400.0, replace_at=[])
    late = part.cost_by_window(
        [500.0, 2_000.0], age=400.0, replace_at=[2_000.0, 2_500.0]
    )
    for got in (never, late):
        for a, b in zip(
            [*alone.windows, alone.total], [*got.windows, got.total]
        ):
            np.testing.assert_allclose(
                a.failure_probabilities, b.failure_probabilities, atol=1e-7
            )
            assert b.expected_planned == 0.0


def test_a_fleet_s_seals():
    part = seal(surv.Weibull.from_params([1_100.0, 2.5]))
    ends, times = [500.0, 2_000.0], [300.0, 1_200.0, 1_900.0]
    alone = [
        part.cost_by_window(ends, age=age, replace_at=times)
        for age in (0.0, 700.0)
    ]
    # Counted without prices: a part with neither.
    fleet = NonRepairable(part.reliability).counts_by_window(
        ends, age=[0.0, 700.0], units=[2, 1], replace_at=times
    )
    assert (fleet.policy, fleet.units) == ("block replacement", 3)
    for k, seals in enumerate((3, 6, 9)):
        new, old = (
            [*one.windows, one.total][k].failure_probabilities for one in alone
        )
        by_hand = np.convolve(np.convolve(new, new), old)
        w = [*fleet.windows, fleet.total][k]
        got = np.zeros(len(by_hand))
        rows = np.asarray(w.failures)
        got[rows] = w.probabilities.sum(axis=1)
        np.testing.assert_allclose(got, by_hand, atol=1e-9)
        assert w.expected_planned == pytest.approx(seals, rel=1e-9)


# -- on dates -----------------------------------------------------------------


@pytest.mark.parametrize(
    "rule",
    [
        Recurrence.every(3, "months", "2027-02-28"),
        Recurrence.monthly(weekday="Sun", nth=-1),
        Recurrence.weekly("Wed", every=7, anchor="2027-01-06"),
        Usage(300.0),
    ],
    ids=["quarterly", "last Sunday", "7-weekly", "every 300 hours"],
)
def test_the_expected_numbers_are_task_value_s(rule):
    usage = weekdays().forecast("2027-01-01", "2028-07-01")
    part = seal(surv.Weibull.from_params([1_000.0, 2.2]))
    readings = {"last_done_reading": 0.0} if isinstance(rule, Usage) else {}
    task = Task("new seal", every=rule, cost=NEW, **readings)
    does = Replaces(part)
    got = failures_by_period(does, usage, "quarter", task=task, age=850.0)
    worth = task_value(task, does, usage, period="quarter", age=850.0)
    np.testing.assert_allclose(
        got.expected_failures, worth.failures_with, atol=1e-6
    )
    np.testing.assert_allclose(got.expected_cost, worth.with_task, atol=0.005)
    np.testing.assert_allclose(
        NEW * got.expected_planned, worth.task_cost, rtol=1e-12
    )
    assert got.total["expected_planned"] == pytest.approx(len(worth.dates))
    # The chance of a failure by each end: from the counts over each span.
    for end, chance in zip(got.model_ends, got.probability):
        span = part.cost_distribution(
            end, age=850.0, replace_at=worth.model_times
        )
        assert chance == pytest.approx(
            1.0 - span.failure_probabilities[0], abs=1e-9
        )


def test_a_service_on_a_day_the_pump_stands_is_in_its_own_month():
    # On the weekend that ends January 2027 the pump's clock reads what it
    # reads as February starts.
    usage = weekdays().forecast("2027-01-04", "2027-03-01")
    part = seal(surv.Weibull.from_params([1_000.0, 2.2]))

    def by_month(*dates):
        return failures_by_period(
            Replaces(part),
            usage,
            task=service(Recurrence.on(dates)),
            age=850.0,
            discount=0.07,
            seed=105,
        )

    sunday, monday = by_month("2027-01-31"), by_month("2027-02-01")
    both = by_month("2027-01-30", "2027-01-31")
    assert sunday.model_ends.tolist() == [320.0, 640.0]
    assert sunday.expected_planned == pytest.approx([1.0, 0.0], abs=1e-12)
    assert monday.expected_planned == pytest.approx([0.0, 1.0], abs=1e-12)
    # Each date takes a seal, whether or not the pump ran in between.
    assert both.expected_planned == pytest.approx([2.0, 0.0], abs=1e-12)
    life = part.reliability
    january = 1.0 - life.sf(1_170.0) / life.sf(850.0)
    for got in (sunday, monday, both):
        np.testing.assert_array_equal(
            got.expected_failures, sunday.expected_failures
        )
        np.testing.assert_allclose(
            got.probability,
            [january, 1.0 - (1.0 - january) * life.sf(320.0)],
            rtol=1e-12,
        )
        spent = NEW * got.expected_planned
        np.testing.assert_array_equal(
            got.cost_high - spent, sunday.cost_high - [NEW, 0.0]
        )
        # The seals at their dates: the rest is the failures', the same.
        days = [
            (d - date(2027, 1, 4)).days
            for d in {
                id(sunday): [date(2027, 1, 31)],
                id(monday): [date(2027, 2, 1)],
                id(both): [date(2027, 1, 30), date(2027, 1, 31)],
            }[id(got)]
        ]
        seals = sum(NEW * 1.07 ** (-d / 365.25) for d in days)
        alone = sunday.npv - NEW * 1.07 ** (-27 / 365.25)
        assert got.npv - seals == pytest.approx(alone, rel=1e-9)
        assert got.expected_npv.sum() == pytest.approx(got.npv, rel=1e-12)


def test_a_service_as_the_forecast_starts_is_a_new_part():
    usage = weekdays().forecast("2027-01-04", "2027-03-01")
    part = seal(surv.Weibull.from_params([1_000.0, 2.2]))
    task = service(Recurrence.on(["2027-01-04"]))
    asked = {"discount": 0.07, "seed": 105}
    got = failures_by_period(
        Replaces(part), usage, task=task, age=850.0, **asked
    )
    new = failures_by_period(part, usage, **asked)
    assert got.expected_planned == pytest.approx([1.0, 0.0], abs=1e-12)
    np.testing.assert_allclose(
        got.expected_failures, new.expected_failures, atol=1e-9
    )
    np.testing.assert_allclose(got.probability, new.probability, rtol=1e-12)
    assert got.npv == pytest.approx(NEW + new.npv, rel=1e-9)


def test_a_pump_that_never_runs_still_takes_its_seals():
    plan = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"),
        outages=[("2026-11-01", "2027-09-01")],
    )
    usage = plan.forecast("2026-11-16", "2027-08-01")
    got = failures_by_period(
        Replaces(seal()),
        usage,
        "quarter",
        task=service(),
        age=AGE,
        discount=0.07,
        seed=1,
    )
    assert np.all(got.expected_failures == 0.0)
    assert np.all(got.probability == 0.0)
    assert got.expected_planned == pytest.approx(
        [0.0, 1.0, 0.0, 1.0], abs=1e-12
    )
    days = np.array([(d - START).days for d in SERVICES[:2]])
    worth = NEW * 1.07 ** (-days / 365.25)
    np.testing.assert_allclose(
        got.expected_npv, [0.0, worth[0], 0.0, worth[1]], rtol=1e-12
    )
    for value in (got.npv, got.total["npv_low"], got.total["npv_high"]):
        assert value == pytest.approx(worth.sum(), rel=1e-12)


def test_present_values(pump):
    task, does = service(), Replaces(seal())
    asked = {"task": task, "discount": 0.07, "seed": 104, "age": AGE}
    got = failures_by_period(does, pump, **asked)
    worth = task_value(task, does, pump, discount=0.07, age=AGE)
    np.testing.assert_allclose(got.expected_npv, worth.with_task, rtol=1e-9)
    assert got.npv == pytest.approx(got.expected_npv.sum(), rel=1e-12)
    assert 0.0 < got.npv_precision < 1e-3 * got.npv
    # The range, against the plan simulated here: a failure's cost from the
    # hour it falls in a shift, a service's from its midnight.
    runs = 200_000
    clock = np.array([hours(START, d) for d in SERVICES])
    np.testing.assert_allclose(worth.model_times, clock)
    # (A seal at its age: past its first event with chance 0.33628.)
    rng = np.random.default_rng(105)
    run = np.arange(runs)
    worn = EVENTS * AGE
    ended = np.where(
        rng.random(runs) < worn / (1.0 + worn),
        rng.exponential(1.0 / EVENTS, runs),
        rng.gamma(2.0, 1.0 / EVENTS, runs),
    )
    who, when = [], []
    ends = [*clock, hours(START, END)]
    for k, b in enumerate(ends):
        run = np.arange(runs)
        at = ended if k == 0 else ends[k - 1] + rng.gamma(2.0, 3e3, runs)
        while run.size:
            run, at = run[at < b], at[at < b]
            who.append(run)
            when.append(at)
            at = at + rng.gamma(2.0, 1.0 / EVENTS, run.size)
    who, when = np.concatenate(who), np.concatenate(when)
    shifts, inside = np.divmod(when, 16.0)
    days = 7.0 * (shifts // 5.0) + shifts % 5.0 + (6.0 + inside) / 24.0
    drawn = np.bincount(
        who, weights=FAILED * 1.07 ** (-days / 365.25), minlength=runs
    )
    midnights = np.array([(d - START).days for d in SERVICES], float)
    drawn += NEW * float(np.sum(1.07 ** (-midnights / 365.25)))
    assert got.npv == pytest.approx(
        drawn.mean(), abs=4.0 * drawn.std() / math.sqrt(runs)
    )
    assert got.total["npv_low"] == pytest.approx(drawn.min(), rel=1e-12)
    low, high = np.percentile(drawn, [94.0, 96.0])
    assert low < got.total["npv_high"] < high
    # A month with a service in it is worth its seal at the least.
    january = [s.date() for s in got.starts].index(date(2027, 1, 1))
    assert got.npv_low[january] == pytest.approx(
        NEW * 1.07 ** (-midnights[0] / 365.25), rel=1e-12
    )
    # No discount: the costs as they fall.
    flat = failures_by_period(does, pump, **{**asked, "discount": 0.0})
    np.testing.assert_allclose(flat.expected_npv, flat.expected_cost)


def test_a_life_in_calendar_time_and_the_task_s_own_price():
    # A battery, in years on the calendar, changed every other 1 March.
    life = surv.Weibull.from_params([4.0, 3.0])
    part = seal(life, planned_cost=None)
    usage = UsageForecast.calendar("2027-01-01", "2033-01-01")
    task = Task(
        "new battery",
        every=Recurrence.yearly(month=3, day=1, every=2, anchor="2027-01-01"),
        cost=250.0,
    )
    got = failures_by_period(
        Replaces(part), usage, "year", task=task, age=1.0, unit="years"
    )
    assert np.round(got.expected_planned).tolist() == [1, 0, 1, 0, 1, 0]
    np.testing.assert_allclose(
        got.expected_cost,
        250.0 * got.expected_planned + FAILED * got.expected_failures,
    )
    first = float(usage.model_time("2027-03-01", unit="years"))
    assert got.probability[0] == pytest.approx(
        1.0
        - life.sf(1.0 + first)
        / life.sf(1.0)
        * life.sf(got.model_ends[0] - first),
        rel=1e-9,
    )


# -- refused ------------------------------------------------------------------


def test_refusals(pump):
    task, part = service(), seal()
    with pytest.raises(TypeError, match=r"replaces it.*give\s+task="):
        failures_by_period(Replaces(part), pump)
    with pytest.raises(TypeError, match=r"Replaces\(part\) or Services\("):
        failures_by_period(part, pump, task=task)
    for policy in ({"every": 500.0}, {"since_renewal": 5.0}, {"resets": True}):
        with pytest.raises(ValueError, match="The task says when"):
            failures_by_period(Replaces(part), pump, task=task, **policy)
    with pytest.raises(ValueError, match="they are one price"):
        failures_by_period(Replaces(part), pump, task=service(cost=700.0))
    with pytest.raises(ValueError, match="give the task's cost="):
        failures_by_period(Replaces(seal(planned_cost=None)), pump, task=task)
    with pytest.raises(ValueError, match="unplanned_cost"):
        failures_by_period(
            Replaces(seal(unplanned_cost=None)), pump, task=task
        )
    with pytest.raises(ValueError, match=r"task_value\(task, Replaces"):
        failures_by_period(
            Replaces(part), pump, task=task, discount=0.07, for_ever=True
        )


def test_refused_times():
    part = seal()
    for times in ([20.0, 10.0], [-1.0], [math.nan], [[1.0], [2.0]], "soon"):
        with pytest.raises(ValueError, match="replace_at must be"):
            part.cost_by_window([100.0], replace_at=times)
    with pytest.raises(ValueError, match="give no every"):
        part.counts_by_window([100.0], 50.0, replace_at=[10.0])
    with pytest.raises(ValueError, match="not both"):
        part.cost_distribution(
            100.0,
            replace_at=[10.0],
            rounds=InspectionRounds([10.0], pf_interval=5.0),
        )
    with pytest.raises(ValueError, match="planned_cost"):
        seal(planned_cost=None).cost_by_window([100.0], replace_at=[10.0])


def test_the_first_months_of_a_new_part_after_an_old_one_s_failures():
    """A steep life: the old part fails often, and one just put in with a
    chance far below what rounding leaves of all those before it. In its
    first months it fails once at most: at ``F``, worth ``F``'s own integral
    of the discount."""
    scale, shape = 6_000.0, 12.0
    part = seal(surv.Weibull.from_params([scale, shape]))
    rule = Recurrence.every(6, "months", "2027-01-01")
    task = Task("change", every=rule, cost=NEW)
    usage = UsageForecast.calendar("2026-07-01", "2028-07-01")
    asked = {"task": task, "discount": 0.07, "age": 5_000.0}
    months = failures_by_period(Replaces(part), usage, period="month", **asked)
    del asked["task"]
    worth = task_value(task, Replaces(part), usage, period="month", **asked)
    assert months.expected_failures[:6].sum() > 0.5
    x, w = np.polynomial.legendre.leggauss(40)
    rate = math.log(1.07) / (24.0 * 365.25)
    # Each change's first two months.
    first = date(2026, 7, 1)
    changes = [date(2027, 1, 1), date(2027, 7, 1), date(2028, 1, 1)]
    months_long = [(31, 28), (31, 31), (31, 29)]
    for k, change, days in zip((6, 12, 18), changes, months_long):
        start = 24.0 * (change - first).days
        a = 0.0
        for month, day in enumerate(days, k):
            b = a + 24.0 * day
            fails = (np.array([a, b]) / scale) ** shape
            right = -math.expm1(fails[0] - fails[1]) * math.exp(-fails[0])
            assert 1e-14 < right < 1e-6
            for found in (months.expected_failures, worth.failures_with):
                assert found[month] == pytest.approx(right, rel=1e-6)
            t = 0.5 * (a + b) + 0.5 * (b - a) * x
            density = shape / scale * (t / scale) ** (shape - 1)
            density = density * np.exp(-((t / scale) ** shape))
            present = (
                0.5 * (b - a) * w @ (density * np.exp(-rate * (start + t)))
            )
            price = NEW * math.exp(-rate * start) * (month == k)
            assert months.expected_npv[month] == pytest.approx(
                price + FAILED * present, rel=1e-5
            )
            a = b
