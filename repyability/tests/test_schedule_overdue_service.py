"""UC-111 of ``repyability/schedule/README.md``: a unit whose service keeps it
on its life, and which fails faster while that service is overdue."""

import json
from math import exp

import numpy as np
import pytest
import surpyval as surv
from autograd import numpy as anp
from scipy import stats

from repyability import NonRepairable, value_plan
from repyability.maintenance import (
    ImperfectRepair,
    Inspection,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.maintenance._serviced_counts import ServicesAt
from repyability.maintenance._window_outcomes import window_costs
from repyability.schedule import (
    DutyPlan,
    HazardRatio,
    Recurrence,
    Services,
    Shifts,
    Task,
    Usage,
    UsageForecast,
    failures_by_period,
    task_value,
)
from repyability.schedule._service import effect_from_dict, effect_to_dict

#: UC-67's gearbox: 4,000 h old on 1 January 2027, running round the clock.
SCALE, SHAPE, AGE = 8760.0, 3.0, 4000.0
LIFE = surv.Weibull.from_params([SCALE, SHAPE])
YEAR = UsageForecast.calendar("2027-01-01", "2028-01-01")
MONTHS = 24.0 * np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
END = float(MONTHS[-1])
IN_PLACE = ImperfectRepair(q=1.0)
#: Its life is that of gearboxes on new oil each quarter, 92 days at the
#: most; on older oil it fails 2.5 times as often.
LATE, RATIO = 24.0 * 92, 2.5
OIL = HazardRatio(RATIO, overdue_after=LATE)
#: The dates the oil is changed on, and when they are, in hours.
QUARTERLY = Recurrence.every(3, "months", "2027-04-01"), (
    2160.0,
    4344.0,
    6552.0,
)
HALF_YEARLY = Recurrence.every(6, "months", "2027-07-01"), (4344.0,)
DROPPED = Recurrence.on(["2030-01-01"]), ()
#: Once, on 1 July, whenever it was last changed.
ONCE = Recurrence.on(["2027-07-01"])


def gearbox(in_place=False, life=LIFE, price=12000.0, **more):
    """The gearbox's plan: a failure takes no time to put right."""
    if in_place:
        more["imperfect_repair"] = IN_PLACE
    return UnitPlan(life, "instant", prices=Prices(repair=price), **more)


def change(every, **more):
    """The oil change, last done as the forecast starts."""
    return Task(
        "oil change",
        every=every,
        cost=800.0,
        **{"last_done": "2027-01-01", **more},
    )


def forecast(plan, task, effect=OIL, usage=YEAR, period="month", **more):
    return failures_by_period(
        Services(plan, effect),
        usage,
        period,
        task=task,
        **{"age": AGE, **more},
    )


def hazard(x):
    """The gearbox's cumulative hazard, from new to age ``x``."""
    return (np.asarray(x, float) / SCALE) ** SHAPE


def ran(age, start, end, services, since=0.0, late=LATE, ratio=RATIO):
    """By hand: the hazard a gearbox ``age`` old at ``start``, ``since`` after
    its last service, has run through by ``end``, serviced at ``services``:
    its life's, and ``ratio`` times it from ``late`` after a service to the
    next."""

    def level(t):
        return float(hazard(age + t - start))

    total = level(end) - level(start)
    done = [start - since, *(s for s in services if start <= s < end)]
    for last, following in zip(done, [*done[1:], end]):
        begins = max(last + late, start)
        if begins < following:
            total += (ratio - 1.0) * (level(following) - level(begins))
    return total


def rate(age, start, t, services, late=LATE, ratio=RATIO):
    """By hand: that gearbox's hazard at ``t``, serviced at its start."""
    last = max([start, *(s for s in services if start <= s <= t)])
    own = SHAPE / SCALE * ((age + t - start) / SCALE) ** (SHAPE - 1.0)
    return own * (ratio if t > last + late else 1.0)


def pieces(start, services, nodes=12):
    """Quadrature's times from ``start`` to the year's end, and their
    weights, cut wherever a gearbox put in then, or later, bends."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    cuts = {start, END, start + LATE}
    for s in (0.0, *services, END):
        cuts |= {s, s - LATE, s + LATE}
    edges = np.array(sorted(c for c in cuts if start <= c <= END))
    half, middle = np.diff(edges) / 2.0, (edges[1:] + edges[:-1]) / 2.0
    times = middle[:, None] + half[:, None] * x
    return times.ravel(), (half[:, None] * w).ravel()


# ----------------------------------------------------------- the hand answer


@pytest.mark.parametrize(
    "every, failures, cost",
    [
        (QUARTERLY, 2.99537, 35944.45),
        (HALF_YEARLY, 5.77196, 69263.49),
        (DROPPED, 7.09737, 85168.44),
    ],
)
def test_uc111_the_gearbox_repaired_in_place(every, failures, cost):
    """The dates alone say its hazard, so its failures come at random at it: a
    Poisson count, in every month and over the year."""
    rule, services = every
    found = forecast(gearbox(True), change(rule))
    assert (found.policy, found.method) == ("serviced", "exact")
    running = np.array([ran(AGE, 0.0, t, services) for t in MONTHS])
    each = np.diff(running, prepend=0.0)
    assert found.expected_failures == pytest.approx(each, rel=1e-12)
    assert found.expected_cost == pytest.approx(12000.0 * each, rel=1e-12)
    assert found.probability == pytest.approx(-np.expm1(-running), rel=1e-12)
    assert np.array_equal(found.failures_low, stats.poisson.ppf(0.05, each))
    assert np.array_equal(found.failures_high, stats.poisson.ppf(0.95, each))
    # The numbers of the use case.
    total = found.total
    assert total["expected_failures"] == pytest.approx(failures, abs=5e-6)
    assert total["expected_cost"] == pytest.approx(cost, abs=5e-3)
    chances = np.array(total["failure_probabilities"])
    assert chances == pytest.approx(
        stats.poisson.pmf(np.arange(chances.size), running[-1]), abs=1e-15
    )


@pytest.mark.parametrize(
    "every, failures, chances",
    [
        (QUARTERLY, 1.14899, [0.0500, 0.7565, 0.1880, 0.0054]),
        (HALF_YEARLY, 1.43508, [0.0031, 0.5749, 0.4058, 0.0160]),
        (DROPPED, 1.49021, [0.0008, 0.5316, 0.4444, 0.0230]),
    ],
)
def test_uc111_the_gearbox_replaced_when_it_fails(every, failures, chances):
    """No failure, one and two over the year against their integrals: the
    gearbox put in at ``s`` comes on new oil, changed with the rest."""
    rule, services = every
    found = forecast(gearbox(), change(rule))
    assert (found.policy, found.method) == ("serviced", "numerical")

    def none(age, start):
        return exp(-ran(age, start, END, services))

    def after_one(age, start, then):
        """The chance that it fails, and ``then`` from when it does."""
        return sum(
            weight
            * rate(age, start, s, services)
            * exp(-ran(age, start, s, services))
            * then(0.0, s)
            for s, weight in zip(*pieces(start, services))
        )

    def one(age, start):
        return after_one(age, start, none)

    worked = found.total["failure_probabilities"]
    assert worked[0] == pytest.approx(none(AGE, 0.0), abs=1e-12)
    assert worked[1] == pytest.approx(one(AGE, 0.0), abs=1e-6)
    assert worked[2] == pytest.approx(after_one(AGE, 0.0, one), abs=1e-6)
    assert sum(worked) == pytest.approx(1.0, abs=1e-8)
    # The numbers of the use case.
    total = found.total
    assert total["expected_failures"] == pytest.approx(failures, abs=5e-6)
    assert np.round(worked[:4], 4).tolist() == chances
    # The first failure does not care what follows it.
    first = [-np.expm1(-ran(AGE, 0.0, t, services)) for t in MONTHS]
    assert found.probability == pytest.approx(first, rel=1e-12)


# -------------------------------------------------- other references


def never_serviced(x, eta, beta):
    """The cumulative hazard of a life that is never serviced, from new."""
    own = (anp.minimum(x, LATE) / eta) ** beta
    return own + RATIO * ((x / eta) ** beta - own)


@pytest.mark.parametrize("age", [0.0, 1000.0, 4000.0])
def test_never_serviced_is_a_life_of_its_own(age):
    """An oil change never done, and due after the forecast: the gearbox is
    on the oil it came with, so its life is a life, whose failures the
    package works out in another way."""
    bounds = ((0, None), (0, None))
    life = surv.CustomDistribution(
        "UC-111's", never_serviced, ["eta", "beta"], bounds, (0, np.inf)
    ).from_params([SCALE, SHAPE])
    part = NonRepairable(life, unplanned_cost=12000.0)
    alone = failures_by_period(part, YEAR, age=age, unit="hours")
    never = change(Usage(50_000.0, first=50_000.0), last_done=None)
    found = forecast(gearbox(), never, age=age)
    assert any(f"run {age:g} hours" in note for note in found.notes)
    for name in ("expected_failures", "probability", "failures_high"):
        assert getattr(found, name) == pytest.approx(
            getattr(alone, name), abs=1e-6
        )
    n = 5
    assert found.total["failure_probabilities"][:n] == pytest.approx(
        alone.total["failure_probabilities"][:n], abs=1e-6
    )


@pytest.mark.parametrize("in_place", [False, True])
def test_a_service_done_in_time_leaves_the_life_as_it_is(in_place):
    """As it is with no effect stated: on dates sooner than it is overdue,
    exactly when it is, or with a hazard no higher then."""
    plan = gearbox(in_place)
    alone = forecast(plan, change(HALF_YEARLY[0]), None)
    two_monthly = Recurrence.every(2, "months", "2027-03-01")
    on_the_day = Recurrence.every(92, "days", "2027-04-03")
    for rule, effect in [
        (two_monthly, OIL),
        (on_the_day, OIL),
        (HALF_YEARLY[0], HazardRatio(1.0, overdue_after=LATE)),
    ]:
        found = forecast(plan, change(rule), effect)
        assert found.expected_failures == pytest.approx(
            alone.expected_failures, abs=1e-12 if in_place else 2e-6
        )
    assert any("taken as none" in note for note in found.notes)


def test_a_constant_failure_rate():
    """A gearbox that fails at random fails 2.5 times as often on old oil:
    in place, that is by how long its oil is old; and put in new as it
    fails, its oil is new too, so it fails less."""
    life = surv.Exponential.from_params([1.0 / 3000.0])
    task = change(HALF_YEARLY[0])
    old = (4344.0 - LATE) + (END - 4344.0 - LATE)
    found = forecast(gearbox(True, life), task, unit="hours")
    in_place = found.total["expected_failures"]
    assert in_place == pytest.approx((END + 1.5 * old) / 3000.0, rel=1e-12)
    replaced = forecast(gearbox(life=life), task, unit="hours")
    assert END / 3000.0 < replaced.total["expected_failures"] < in_place


UNEVEN = ["2027-01-01", "2027-02-20", "2027-02-20", "2027-07-03", "2027-10-30"]
#: Those dates in hours, once each.
DAYS = (0.0, 24.0 * 50, 24.0 * 183, 24.0 * 302)
QUARTERS = MONTHS[[2, 5, 8, 11]]


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize(
    "ratio, late, since",
    [(2.5, LATE, 0.0), (4.0, 700.0, 900.0), (0.5, 1000.0, 400.0)],
)
def test_each_against_a_simulation(ratio, late, since, in_place):
    """Services unevenly apart, or one alone, with the gearbox overdue at the
    start or not, against gearboxes drawn one at a time here."""
    effect = HazardRatio(ratio, overdue_after=late, since=since)
    # (Serviced as the forecast starts, it does not matter when it last was.)
    services = DAYS[2:3] if since else DAYS
    dates = UNEVEN[3:4] if since else UNEVEN
    task = change(Recurrence.on(dates), last_done=None)
    found = forecast(gearbox(in_place), task, effect, period="quarter")
    rng = np.random.default_rng(111)
    runs = 20_000
    counts = np.zeros((runs, 4))
    for r in range(runs):
        age, now, done, k = AGE, 0.0, -since, 0
        spent = rng.exponential()
        while now < END:
            stop = service = services[k] if k < len(services) else END
            times = ratio
            if now < done + late:
                stop, times = min(service, done + late), 1.0
            # The age at which the hazard left to it is spent.
            fails = SCALE * (float(hazard(age)) + spent / times) ** (1 / SHAPE)
            if now + fails - age < stop:
                now += fails - age
                counts[r, np.searchsorted(QUARTERS, now, side="right")] += 1
                spent = rng.exponential()
                age, done = (fails, done) if in_place else (0.0, now)
                continue
            spent -= times * float(hazard(age + stop - now) - hazard(age))
            age, now = age + stop - now, stop
            if stop == service and k < len(services):
                done, k = now, k + 1
    error = counts.std(axis=0) / np.sqrt(runs)
    assert np.all(
        np.abs(counts.mean(axis=0) - found.expected_failures) < 4.0 * error
    )
    shares = np.bincount(counts.sum(axis=1).astype(int)) / runs
    chances = np.array(found.total["failure_probabilities"])
    chances = np.append(chances, np.zeros(shares.size))[: shares.size]
    error = np.sqrt(chances * (1.0 - chances) / runs)
    assert np.all(np.abs(shares - chances) < 4.0 * error + 1.0 / runs)


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize(
    "ratio, late, since", [(2.5, LATE, 0.0), (4.0, 700.0, 900.0)]
)
def test_the_runs_the_present_values_ranges_come_from(
    ratio, late, since, in_place
):
    """The gearboxes drawn for them have the counts worked out."""
    services = ServicesAt(
        (1200.0, 1200.0, 2928.0, 7248.0),
        ratio=ratio,
        overdue_after=late,
        since=since,
        in_place=in_place,
    )
    part = NonRepairable(LIFE, unplanned_cost=1.0)
    edges = np.r_[0.0, QUARTERS]
    asked = {"age": AGE, "at": services}
    worked = window_costs(part, edges, **asked)
    runs = 40_000
    drawn = window_costs(
        part, edges, **asked, method="simulate", mc_samples=runs, seed=11
    )
    spread = np.append(
        worked.standard_deviation, worked.total.standard_deviation
    )
    found = np.append(drawn.mean, drawn.total.mean)
    ref = np.append(worked.mean, worked.total.mean)
    assert np.all(np.abs(found - ref) < 4.0 * spread / np.sqrt(runs))


def test_a_life_that_ends():
    """No gearbox is older than 6,000 h: a uniform life, on old oil from
    1,000 h, survives to ``t`` with the chance ``1 - t / 6000``, and past
    1,000 h with ``5/6`` of the rest's to the power 3."""
    life = surv.Uniform.from_params([0.0, 6000.0])
    never = change(Usage(50_000.0, first=50_000.0), last_done=None)
    effect = HazardRatio(3.0, overdue_after=1000.0)
    found = forecast(gearbox(life=life), never, effect, age=0.0, unit="hours")
    left = 1.0 - np.minimum(MONTHS, 6000.0) / 6000.0
    kept = np.where(MONTHS > 1000.0, 5 / 6 * (left / (5 / 6)) ** 3, left)
    assert found.probability == pytest.approx(1.0 - kept, abs=1e-12)
    assert found.total["failure_probabilities"][0] < 1e-15
    # Past it, a repair in place is no repair.
    with pytest.raises(ValueError, match="without end"):
        forecast(gearbox(True, life), never, effect, age=0.0, unit="hours")
    with pytest.raises(ValueError, match="without end"):
        task_value(
            never, Services(gearbox(True, life), effect), YEAR, unit="hours"
        )
    # One that ends before it is overdue is as if left alone.
    later = HazardRatio(3.0, overdue_after=7000.0)
    found, alone = (
        forecast(gearbox(life=life), never, does, age=0.0, unit="hours")
        for does in (later, None)
    )
    assert found.expected_failures == pytest.approx(
        alone.expected_failures, abs=1e-6
    )
    assert found.probability == pytest.approx(alone.probability, abs=1e-12)


def test_the_error_it_states():
    """A gearbox soon overdue, and twenty times as likely to fail then, 600 h
    after its last oil: with a change on 1 July and with none, its failures
    against its renewal equation solved by hand, to within the error given.
    (On a grid that did not start a cell where it is overdue, they would be
    further out than that.)"""
    effect = HazardRatio(20.0, overdue_after=1234.5, since=600.0)
    worth = task_value(
        change(ONCE), Services(gearbox(), effect), YEAR, age=AGE
    )
    out = abs(worth.total["failures_with"] - 2.9510985650)
    out += abs(worth.total["failures_without"] - 3.1377992085)
    assert out < worth.precision / 12000.0 < 1e-5


# --------------------------------------------------- since the last service


@pytest.mark.parametrize(
    "every, more, given, since, how",
    [
        # Changed on 1 December, 31 days before; as the forecast starts; and
        # before the gearbox was put in.
        (None, {"last_done": "2026-12-01"}, None, 744.0, "by the duty plan"),
        (None, {}, None, 0.0, "from the task's last date"),
        (None, {"last_done": "2020-01-01"}, None, AGE, "none since it was"),
        # Not said, or said of the effect.
        (None, {"last_done": None}, None, 0.0, "taken as just done"),
        (None, {"last_done": None}, 1000.0, 1000.0, "the effect's since="),
        (None, {}, 1000.0, 1000.0, "the effect's since="),
        # By use: at 51,200 on a meter now at 52,000, whatever the date;
        # before the gearbox was put in; and never.
        (
            Usage(3000.0),
            {"last_done": None, "last_done_reading": 51_200.0},
            None,
            800.0,
            "from the task's last reading",
        ),
        (
            Usage(3000.0),
            {
                "last_done": "2026-06-01",
                "last_done_reading": {"hours": 51_200.0},
            },
            None,
            800.0,
            "from the task's last reading",
        ),
        (
            Usage(12_600.0),
            {"last_done": None, "last_done_reading": 41_000.0},
            None,
            AGE,
            "none since it was put in",
        ),
        (
            Usage(5000.0, first=53_000.0),
            {"last_done": None},
            None,
            AGE,
            "none since it was put in",
        ),
    ],
)
def test_when_the_last_service_was(every, more, given, since, how):
    usage = UsageForecast.calendar(
        "2027-01-01", "2028-01-01", readings={"hours": 52_000.0}
    )
    services = {
        None: (4344.0,),
        Usage(3000.0): (2200.0, 5200.0, 8200.0),
        Usage(12_600.0): (1600.0,),
        Usage(5000.0, first=53_000.0): (1000.0, 6000.0),
    }[every]
    effect = HazardRatio(RATIO, overdue_after=LATE, since=given)
    task = change(every or ONCE, **more)
    found = forecast(gearbox(True), task, effect, usage)
    running = [ran(AGE, 0.0, t, services, since) for t in MONTHS]
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )
    said = [note for note in found.notes if "since its last service w" in note]
    assert len(said) == 1 and f"run {since:g} hours" in said[0]
    assert how in said[0]


# ------------------------------------------------------------ on the calendar


def test_a_service_kept_waiting_for_a_visit():
    """On weekday shifts the gearbox ages, and its oil, only as it runs: 800 h
    of oil at 16 h a weekday lasts ten weeks, and a visit is the first
    Sunday of a month."""
    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2028-01-01"
    )
    task = change(
        Usage(800.0),
        last_done=None,
        last_done_reading=0.0,
        visits=Recurrence.monthly(weekday="Sun", nth=1),
    )
    effect = HazardRatio(RATIO, overdue_after=800.0)
    found = forecast(gearbox(True), task, effect, usage)
    # The 50th weekday of the year is 11 March; the visit after is on 4 April
    # (66 weekdays so far), the next one's 50th on 11 June, seen to on 4 July
    # (131), and then 10 September, on 3 October (196).
    dates = task.due("2027-01-01", "2027-12-31", usage).done
    assert [str(day) for day in dates] == [
        "2027-04-04",
        "2027-07-04",
        "2027-10-03",
    ]
    services = [16.0 * 66, 16.0 * 131, 16.0 * 196]
    ends = np.asarray(usage.model_time(list(found.ends)), float)
    running = [ran(AGE, 0.0, t, services, late=800.0) for t in ends]
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )


def test_a_life_counted_in_starts():
    """A gearbox its starts wear, two a day, and its oil: from its own
    meter."""
    two = [("Mon-Sun", "06:00", "10:00"), ("Mon-Sun", "14:00", "18:00")]
    usage = DutyPlan(Shifts(two)).forecast("2027-01-01", "2028-01-01")
    life = surv.Weibull.from_params([SCALE / 12.0, SHAPE])
    effect = HazardRatio(RATIO, overdue_after=LATE / 12.0)
    task = change(ONCE, last_done="2026-12-01")
    found = forecast(
        gearbox(True, life),
        task,
        effect,
        usage,
        age=AGE / 12.0,
        unit="starts",
    )
    # Two starts a day of a life in 730 are its hours of a life in 8,760.
    running = [ran(AGE, 0.0, t, (4344.0,), 744.0) for t in MONTHS]
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )
    assert any("had run 62 starts since" in note for note in found.notes)


def test_a_clock_change_since_the_last_service():
    """Sydney's clocks went forward on 4 October: 122 days less an hour."""
    usage = UsageForecast.calendar(
        "2027-01-01", "2028-01-01", time_zone="Australia/Sydney"
    )
    task = change(ONCE, last_done="2026-09-01")
    found = forecast(gearbox(True), task, usage=usage)
    assert any("had run 2927 hours since" in note for note in found.notes)


def test_a_run_that_starts_as_the_service_is_done():
    """A start at midnight is before what is done on that day: 31 starts from
    1 December to the one the forecast starts with."""
    usage = DutyPlan(Shifts("Mon-Sun", "00:00", "04:00")).forecast(
        "2027-01-01", "2028-01-01"
    )
    life = surv.Weibull.from_params([SCALE / 24.0, SHAPE])
    found = forecast(
        gearbox(True, life),
        change(ONCE, last_done="2026-12-01"),
        HazardRatio(RATIO, overdue_after=92.0),
        usage,
        age=AGE / 24.0,
        unit="starts",
    )
    assert any("had run 31 starts since" in note for note in found.notes)
    # A start a day of a life in 365 is its hours of a life in 8,760.
    running = [ran(AGE, 0.0, t, (4344.0,), 744.0) for t in MONTHS]
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )


def test_a_life_in_days():
    """The gearbox's life and its oil's in days of running."""
    life = surv.Weibull.from_params([SCALE / 24.0, SHAPE])
    effect = HazardRatio(RATIO, overdue_after=92.0)
    found = forecast(
        gearbox(True, life),
        change(ONCE, last_done="2026-12-01"),
        effect,
        age=AGE / 24.0,
        unit="days",
    )
    running = [ran(AGE, 0.0, t, (4344.0,), 744.0) for t in MONTHS]
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )
    assert any("had run 31 days since" in note for note in found.notes)


# ------------------------------------------------------------ what it is worth


def test_uc111_what_the_oil_change_is_worth():
    """Repaired in place: the failures it saves at $12,000, less $800 a
    change, month by month."""
    task = change(QUARTERLY[0])
    worth = task_value(task, Services(gearbox(True), OIL), YEAR, age=AGE)
    kept, left = (
        np.diff([ran(AGE, 0.0, t, at) for t in MONTHS], prepend=0.0)
        for at in (QUARTERLY[1], ())
    )
    assert worth.failures_with == pytest.approx(kept, rel=1e-12)
    assert worth.failures_without == pytest.approx(left, rel=1e-12)
    changed = np.isin(np.arange(12), [3, 6, 9])
    assert worth.value == pytest.approx(
        12000.0 * (left - kept) - 800.0 * changed, abs=1e-8
    )
    assert (worth.method, worth.precision) == ("exact", 0.0)
    assert worth.value_lower is None and worth.seed is None
    total = worth.total
    # The numbers of the use case.
    assert total["failures_avoided"] == pytest.approx(4.10200, abs=5e-6)
    assert total["value"] == pytest.approx(46823.985, abs=5e-4)
    assert "3 times in the forecast" in worth.with_words
    assert "not serviced again" in worth.without_words
    # The most a change is worth is what it saves over its dates.
    most = (total["value"] + total["task_cost"]) / total["count"]
    assert most == pytest.approx(16407.995, abs=5e-4)
    even = task_value(
        Task("oil change", every=QUARTERLY[0], cost=most),
        Services(gearbox(True), OIL),
        YEAR,
        age=AGE,
    )
    assert even.total["value"] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    "every, with_it", [(QUARTERLY, 1.14898540), (HALF_YEARLY, 1.43507584)]
)
def test_uc111_worth_to_a_gearbox_replaced(every, with_it):
    """Replaced as it fails, on new oil, it saves less: the change pays each
    quarter, and each half-year it does not. (By hand, the failures solve
    the renewal equation: 1.49020775 with no change.)"""
    task = change(every[0])
    worth = task_value(task, Services(gearbox(), OIL), YEAR, age=AGE)
    assert worth.method == "exact"
    assert 0.0 < worth.precision < 0.1
    total = worth.total
    saved = 12000.0 * (1.49020775 - with_it)
    assert total["value"] == pytest.approx(
        saved - total["task_cost"], abs=worth.precision
    )
    assert (total["value"] > 0.0) == (every is QUARTERLY)
    # By month, as the forecasts have it.
    for name, rule in (("with", every[0]), ("without", DROPPED[0])):
        found = forecast(gearbox(), change(rule))
        assert 12000.0 * getattr(worth, f"failures_{name}") == pytest.approx(
            found.expected_cost, abs=worth.period_precision
        )
    assert any("unit's failures are worked out on a" in n for n in worth.notes)


@pytest.mark.parametrize("escalation", [None, 0.03])
def test_present_values(escalation):
    """Repaired in place, a side's present value is an integral of its
    hazard, and so is that of its failures by period."""
    task, given = change(HALF_YEARLY[0]), {"discount": 0.07}
    if escalation:
        given["escalation"] = escalation
    yearly = 1.07 / (1.0 + (escalation or 0.0))

    def worth(hours):
        return yearly ** (-np.asarray(hours) / 24.0 / 365.25)

    def side(services):
        times, weights = pieces(0.0, services, nodes=30)
        fails = [rate(AGE, 0.0, t, services) for t in times]
        return 12000.0 * float(np.sum(weights * worth(times) * fails))

    kept, left = side(HALF_YEARLY[1]), side(())
    found = task_value(
        task, Services(gearbox(True), OIL), YEAR, age=AGE, **given
    )
    changes = 800.0 * float(worth(HALF_YEARLY[1][0]))
    total = found.total
    assert abs(total["without_task"] - left) < found.precision
    assert abs(total["with_task"] - kept - changes) < found.precision
    assert found.precision < 1e-3 * total["value"]
    months = forecast(gearbox(True), task, seed=5, mc_samples=2000, **given)
    assert months.npv == pytest.approx(kept, abs=2.0 * months.npv_precision)
    low, high = months.total["npv_low"], months.total["npv_high"]
    assert low < kept < high


# ------------------------------------------------------------ as plain data


def test_an_effect_as_plain_data():
    saved = {"kind": "hazard_ratio", "ratio": 2.5, "overdue_after": 2208.0}
    assert effect_to_dict(OIL) == saved
    assert effect_from_dict(json.loads(json.dumps(saved))) == OIL
    since = HazardRatio(3, overdue_after=500, since=0)
    data = {**saved, "ratio": 3.0, "overdue_after": 500.0, "since": 0.0}
    assert effect_to_dict(since) == data
    assert effect_from_dict(data) == since
    with pytest.raises(ValueError, match=r"needs \['overdue_after'\]"):
        effect_from_dict({"kind": "hazard_ratio", "ratio": 2.5})
    with pytest.raises(ValueError, match="grace"):
        effect_from_dict({**saved, "grace": 0.0})


def test_asked_as_json():
    task, plan = change(HALF_YEARLY[0]), gearbox()
    request = {
        "schema": 1,
        "analysis": "task_value",
        "diagram": plan.to_dict(),
        "inputs": {
            "task": task.to_dict(),
            "usage": YEAR.to_dict(),
            "effect": effect_to_dict(OIL),
            "age": AGE,
            "discount": 0.07,
        },
    }
    answer = value_plan(json.loads(json.dumps(request)))
    assert answer["route"]["route"] == "numerical"
    assert "hazard it runs through" in answer["route"]["reason"]
    # No seed: nothing is drawn.
    assert "seed" not in answer["request"]["inputs"]
    worth = task_value(task, Services(plan, OIL), YEAR, age=AGE, discount=0.07)
    assert answer["result"]["total"]["value"] == worth.total["value"]
    try:
        import jsonschema
    except ImportError:
        return
    from repyability import npv_schema

    schema = npv_schema()
    jsonschema.validate(request, {**schema, "$ref": "#/$defs/request"})
    jsonschema.validate(answer, {**schema, "$ref": "#/$defs/answer"})


# ------------------------------------------------------------------ refusals


def test_what_a_hazard_ratio_takes():
    for ratio in (0.0, -1.0, float("nan"), float("inf"), True, "2.5", None):
        with pytest.raises(ValueError, match="ratio must be the hazard's"):
            HazardRatio(ratio, overdue_after=LATE)
    for late in (0.0, -5.0, float("inf"), "2208 h"):
        with pytest.raises(ValueError, match="overdue_after must be how"):
            HazardRatio(RATIO, overdue_after=late)
    for since in (-1.0, float("nan"), float("inf"), "1 h"):
        with pytest.raises(ValueError, match="since must be what the unit"):
            HazardRatio(RATIO, overdue_after=LATE, since=since)
    with pytest.raises(TypeError, match="overdue_after"):
        HazardRatio(RATIO)
    with pytest.raises(TypeError, match=r"or a schedule\.HazardRatio"):
        Services(gearbox(), 2.5)


def test_refusals():
    slow = surv.Exponential.from_params([0.1])
    prices = Prices(repair=1.0)
    task = change(HALF_YEARLY[0])
    alone = "not worked out with a HazardRatio: give a plan whose failures"
    for plan, what in [
        (UnitPlan(LIFE, slow, prices=prices), "repairs take time"),
        (gearbox(duty=0.5), "holds 'duty' too"),
        (gearbox(escalation=0.03), "holds 'escalation' too"),
        (gearbox(tasks=(Inspection(interval=500.0),)), "holds 'inspection'"),
        (
            gearbox(imperfect_repair=ImperfectRepair(q=0.5)),
            "restore the unit partly",
        ),
        (
            gearbox(price=surv.LogNormal.from_params([9.0, 0.5])),
            "drawn afresh",
        ),
    ]:
        services = Services(plan, OIL)
        with pytest.raises(NotImplementedError, match=f"{what}.*{alone}"):
            failures_by_period(services, YEAR, task=task)
        with pytest.raises(NotImplementedError, match=f"{what}.*{alone}"):
            task_value(task, services, YEAR)
    # The last service of a gearbox before this one.
    effect = HazardRatio(RATIO, overdue_after=LATE, since=5000.0)
    with pytest.raises(ValueError, match="the unit before this one"):
        forecast(gearbox(), task, effect)
    with pytest.raises(NotImplementedError, match="for_ever"):
        task_value(
            task, Services(gearbox(), OIL), YEAR, discount=0.07, for_ever=True
        )
    with pytest.raises(ValueError, match="need its plan|needs the unit's"):
        task_value(task, Services(effect=OIL), YEAR)
    # A restoration's words are its own.
    with pytest.raises(NotImplementedError, match="failures_by_period does"):
        forecast(UnitPlan(LIFE, slow, prices=prices), task, Restoration(q=0.6))
