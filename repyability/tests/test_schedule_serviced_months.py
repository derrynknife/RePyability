"""UC-106 of ``repyability/schedule/README.md``: a unit that is serviced, not
replaced, by month, with ranges: the failures a service does not prevent."""

from datetime import date
from math import exp

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from surpyval.recurrent import GeneralizedRenewal

from repyability import NonRepairable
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
    Condition,
    DutyPlan,
    Recurrence,
    Replaces,
    Services,
    Shifts,
    Task,
    UsageForecast,
    failures_by_period,
    task_value,
)

#: UC-67's gearbox: 4,000 h old on 1 January 2027, running round the clock.
SCALE, SHAPE = 8760.0, 3.0
LIFE = surv.Weibull.from_params([SCALE, SHAPE])
YEAR = UsageForecast.calendar("2027-01-01", "2028-01-01")
QUARTERLY = Recurrence.every(3, "months", "2027-04-01")
SERVICE = Task("service", every=QUARTERLY, cost=800.0)
#: The services, and the months' ends, in hours from the start.
SERVICES = [24.0 * 90, 24.0 * 181, 24.0 * 273]
MONTHS = 24.0 * np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
IN_PLACE = ImperfectRepair(q=1.0)


def gearbox(life=LIFE, price=12000.0, **more):
    """The gearbox's plan: a failure takes no time to put right."""
    return UnitPlan(life, "instant", prices=Prices(repair=price), **more)


def forecast(plan, effect, usage=YEAR, period="month", age=4000.0, **more):
    task = more.pop("task", SERVICE)
    return failures_by_period(
        Services(plan, effect), usage, period, task=task, age=age, **more
    )


def hazard(x):
    """The gearbox's cumulative hazard, from new to age ``x``."""
    return (np.asarray(x, float) / SCALE) ** SHAPE


def lived(age, times, leaves=lambda v, u: 0.6 * v, services=SERVICES):
    """By hand, at each of ``times``: the hazard a unit ``age`` old at the
    start has run through, and its age. Each service leaves it at ``leaves(v,
    u)``, from ``v`` before it and ``u`` after the one before."""
    run, ages = [], []
    for t in times:
        total, v, u, now = 0.0, age, 0.0, 0.0
        for s in [s for s in services if s < t]:
            total += float(hazard(v + s - now) - hazard(v))
            v = u = leaves(v + s - now, u)
            now = s
        run.append(total + float(hazard(v + t - now) - hazard(v)))
        ages.append(v + t - now)
    return np.array(run), np.array(ages)


# ----------------------------------------------------------- the hand answer


def test_uc106_the_gearbox_repaired_in_place():
    """The services alone say its age, so its failures come at random at
    their hazard: a Poisson count, in every month and over the year."""
    found = forecast(gearbox(imperfect_repair=IN_PLACE), Restoration(q=0.6))
    assert (found.policy, found.method) == ("serviced", "exact")
    running, _ = lived(4000.0, MONTHS)
    each = np.diff(running, prepend=0.0)
    assert found.expected_failures == pytest.approx(each, rel=1e-12)
    assert found.expected_cost == pytest.approx(12000.0 * each, rel=1e-12)
    assert found.probability == pytest.approx(-np.expm1(-running), rel=1e-12)
    assert found.probability_in_period == pytest.approx(
        -np.expm1(-each), rel=1e-12
    )
    assert np.array_equal(found.failures_low, stats.poisson.ppf(0.05, each))
    assert np.array_equal(found.failures_high, stats.poisson.ppf(0.95, each))
    # The numbers of the use case.
    assert each.round(4).tolist() == [
        *(0.0636, 0.0775, 0.1114, 0.0530, 0.0763, 0.0980),
        *(0.0507, 0.0718, 0.0930, 0.0484, 0.0665, 0.0926),
    ]
    total = found.total
    assert total["expected_failures"] == pytest.approx(0.90286, abs=5e-6)
    assert total["expected_cost"] == pytest.approx(10834.37, abs=5e-3)
    chances = total["failure_probabilities"]
    assert chances == pytest.approx(
        stats.poisson.pmf(np.arange(len(chances)), running[-1]), abs=1e-15
    )
    assert (total["failures_low"], total["failures_high"]) == (0.0, 3.0)
    assert (total["cost_low"], total["cost_high"]) == (0.0, 36000.0)
    # It takes no gearbox, planned or not.
    assert found.expected_planned is None and found.planned_low is None
    assert found.replacements_low is None and found.replacements_high is None
    assert not [k for k in total if "planned" in k or "replacement" in k]


def test_uc106_the_gearbox_replaced_when_it_fails():
    """No failure, one and two over the year against their integrals: the
    gearbox put in at ``s`` runs on from its own date, serviced with the
    rest."""
    found = forecast(gearbox(), Restoration(q=0.6))
    assert (found.policy, found.method) == ("serviced", "numerical")
    end = float(MONTHS[-1])
    cuts = np.array([0.0, *SERVICES, end])
    x, w = np.polynomial.legendre.leggauss(24)

    def points(start):
        """Quadrature's times from ``start`` to the end, and their weights,
        cut at the services."""
        edges = np.array([start, *cuts[cuts > start]])
        half, middle = np.diff(edges) / 2.0, (edges[1:] + edges[:-1]) / 2.0
        times = middle[:, None] + half[:, None] * x
        return times.ravel(), (half[:, None] * w).ravel()

    def lasts(age, start, times):
        """The chance that a gearbox ``age`` old at ``start`` has not failed
        by each of ``times``, and its rate of failing then."""
        after = [s - start for s in SERVICES if s > start]
        run, ages = lived(age, times - start, services=after)
        rate = SHAPE / SCALE * (ages / SCALE) ** (SHAPE - 1.0)
        return np.exp(-run), rate * np.exp(-run)

    def none(age, start):
        return float(lasts(age, start, np.array([end]))[0][0])

    def after_one(age, start, then):
        """The chance that it fails once, and ``then`` from when it does."""
        times, weights = points(start)
        _, fails = lasts(age, start, times)
        return float(np.sum(weights * fails * [then(0.0, s) for s in times]))

    def one(age, start):
        return after_one(age, start, none)

    chances = found.total["failure_probabilities"]
    assert chances[0] == pytest.approx(exp(-0.9028644066454681), abs=1e-12)
    assert chances[1] == pytest.approx(one(4000.0, 0.0), abs=1e-8)
    assert chances[2] == pytest.approx(after_one(4000.0, 0.0, one), abs=1e-8)
    assert sum(chances) == pytest.approx(1.0, abs=1e-8)
    # The numbers of the use case.
    assert found.expected_failures.round(4).tolist() == [
        *(0.0616, 0.0701, 0.0921, 0.0409, 0.0564, 0.0683),
        *(0.0342, 0.0479, 0.0602, 0.0311, 0.0431, 0.0590),
    ]
    total = found.total
    assert total["expected_failures"] == pytest.approx(0.66486, abs=5e-6)
    assert total["expected_cost"] == pytest.approx(7978.38, abs=5e-3)
    assert np.round(chances[:4], 4).tolist() == [
        0.4054,
        0.5260,
        0.0669,
        0.0016,
    ]
    assert (total["failures_low"], total["failures_high"]) == (0.0, 2.0)
    assert (total["cost_low"], total["cost_high"]) == (0.0, 24000.0)
    # A gearbox a failure, and none planned.
    assert found.expected_planned is None
    assert np.array_equal(found.replacements_high, found.failures_high)
    assert total["replacement_probabilities"] == chances
    # The first failure does not care what follows it.
    assert found.probability == pytest.approx(
        -np.expm1(-lived(4000.0, MONTHS)[0]), rel=1e-12
    )


# -------------------------------------------------- other references


def test_failures_at_random_do_not_care_what_a_service_does():
    """At a constant rate an age means nothing: a Poisson count whatever the
    effect, repaired in place or replaced."""
    life = surv.Exponential.from_params([1.0 / 3000.0])
    each = np.diff(MONTHS, prepend=0.0) / 3000.0
    replaced = gearbox(life)
    in_place = gearbox(life, imperfect_repair=IN_PLACE)
    kijima1 = Restoration(q=0.3, model="kijima1")
    effects = [Restoration(q=0.3), Restoration(to_age=700.0), None]
    effects += [Restoration(q=2.0)]
    for plan, effect in [
        *((replaced, effect) for effect in (*effects, kijima1)),
        *((in_place, effect) for effect in effects),
    ]:
        found = forecast(plan, effect, unit="hours")
        assert found.expected_failures == pytest.approx(each, abs=1e-9)
        chances = np.array(found.total["failure_probabilities"])
        n = np.arange(chances.size)
        assert chances == pytest.approx(
            stats.poisson.pmf(n, MONTHS[-1] / 3000.0), abs=1e-7
        )


def test_a_service_as_good_as_new_is_a_replacement():
    """The failures between them are those of UC-105's replacements; what
    the services cost is not in this forecast."""
    part = NonRepairable(LIFE, planned_cost=800.0, unplanned_cost=12000.0)
    ref = failures_by_period(Replaces(part), YEAR, task=SERVICE, age=4000.0)
    for effect in (Restoration(q=0.0), Restoration(to_age=0.0)):
        found = forecast(gearbox(), effect)
        for name in ("expected_failures", "probability"):
            assert getattr(found, name) == pytest.approx(
                getattr(ref, name), abs=1e-7
            )
        n = 5
        assert found.total["failure_probabilities"][:n] == pytest.approx(
            ref.total["failure_probabilities"][:n], abs=2e-6
        )
        assert found.expected_cost == pytest.approx(
            ref.expected_cost - 800.0 * ref.expected_planned, abs=1e-2
        )


def test_a_service_of_no_effect_leaves_the_unit_alone():
    """Its failures are then the unit's own: run to failure where a failure
    replaces it, at the hazard of its age where it is repaired in place."""
    part = NonRepairable(LIFE, unplanned_cost=12000.0)
    alone = failures_by_period(part, YEAR, age=4000.0)
    for effect in (None, Restoration(q=1.0), Restoration(1.0, "kijima1")):
        found = forecast(gearbox(), effect)
        assert found.policy == "serviced"
        assert found.expected_failures == pytest.approx(
            alone.expected_failures, abs=2e-6
        )
        assert any("taken as none" in note for note in found.notes)
        found = forecast(gearbox(imperfect_repair=IN_PLACE), effect)
        assert found.total["expected_failures"] == pytest.approx(
            float(hazard(12760.0) - hazard(4000.0)), rel=1e-12
        )
    assert found.total["expected_failures"] == pytest.approx(2.99537, abs=5e-6)


#: What each effect leaves a unit at, by hand: from ``v`` before a service
#: and ``u`` after the action before.
EFFECTS = [
    (Restoration(q=0.4), lambda v, u: 0.4 * v),
    (Restoration(q=0.4, model="kijima1"), lambda v, u: u + 0.4 * (v - u)),
    (Restoration(to_age=1500.0), lambda v, u: 1500.0 + 0.0 * v),
    (Restoration(q=1.3), lambda v, u: 1.3 * v),
]
UNEVEN = ["2027-01-01", "2027-02-20", "2027-02-20", "2027-05-03", "2027-10-30"]


@pytest.mark.parametrize("effect, leaves", EFFECTS)
def test_each_effect_against_a_simulation(effect, leaves):
    """Services unevenly apart, one as the forecast starts, against the
    gearboxes drawn one at a time here."""
    task = Task("service", every=Recurrence.on(UNEVEN))
    days = [(date.fromisoformat(d) - date(2027, 1, 1)).days for d in UNEVEN]
    services = [24.0 * d for d in sorted(set(days))]
    found = forecast(gearbox(), effect, period="quarter", task=task)
    ends = MONTHS[[2, 5, 8, 11]]
    rng = np.random.default_rng(106)
    runs = 40_000
    counts = np.zeros((runs, 4))
    for r in range(runs):
        v, u, now, k = 4000.0, 0.0, 0.0, 0
        spent = rng.exponential()
        while True:
            # The age at which the hazard since the last failure is spent.
            fails = SCALE * (float(hazard(v)) + spent) ** (1.0 / SHAPE)
            stop = services[k] if k < len(services) else float(ends[-1])
            if now + fails - v < stop:
                now += fails - v
                counts[r, np.searchsorted(ends, now, side="right")] += 1
                v = u = 0.0
                spent = rng.exponential()
                continue
            spent -= float(hazard(v + stop - now) - hazard(v))
            v, now = v + stop - now, stop
            if k == len(services):
                break
            v = u = leaves(v, u)
            k += 1
    error = counts.std(axis=0) / np.sqrt(runs)
    assert np.all(
        np.abs(counts.mean(axis=0) - found.expected_failures) < 4.0 * error
    )
    shares = np.bincount(counts.sum(axis=1).astype(int)) / runs
    chances = np.array(found.total["failure_probabilities"][: shares.size])
    error = np.sqrt(chances * (1.0 - chances) / runs)
    assert np.all(np.abs(shares - chances) < 4.0 * error + 1.0 / runs)
    # Repaired in place, its age at any time is known (but under Kijima I).
    if effect.model == "kijima2":
        found = forecast(
            gearbox(imperfect_repair=IN_PLACE),
            effect,
            period="quarter",
            task=task,
        )
        assert np.cumsum(found.expected_failures) == pytest.approx(
            lived(leaves(4000.0, 0.0), ends, leaves, services[1:])[0],
            rel=1e-12,
        )


@pytest.mark.parametrize("effect, leaves", EFFECTS[:3])
def test_the_diagram_s_simulation_agrees(effect, leaves):
    """``task_value`` runs the plan's diagram, whose rules these are."""
    value = task_value(
        SERVICE,
        Services(gearbox(), effect),
        YEAR,
        age=4000.0,
        period="quarter",
        mc_samples=4000,
        seed=67,
    )
    found = forecast(gearbox(), effect, period="quarter")
    # (A failure's count varies by less than its mean, in a quarter.)
    error = np.sqrt(found.expected_failures / 4000.0)
    assert np.all(
        np.abs(value.failures_with - found.expected_failures) < 4.0 * error
    )


@pytest.mark.parametrize(
    "effect, in_place",
    # (Kijima I in place is refused: when the last repair was is not known.)
    [(effect, False) for effect, _ in EFFECTS]
    + [(effect, True) for effect, _ in EFFECTS if effect.model == "kijima2"],
)
def test_the_runs_the_present_values_ranges_come_from(effect, in_place):
    """The gearboxes drawn for them have the counts worked out."""
    rule = ("to_age", 1500.0) if effect.to_age else (effect.model, effect.q)
    services = ServicesAt(
        (0.0, 1200.0, 1200.0, 2928.0, 7248.0),
        rule=rule[0],
        q=rule[1],
        in_place=in_place,
    )
    part = NonRepairable(LIFE, unplanned_cost=1.0)
    edges = np.r_[0.0, MONTHS[[2, 5, 8, 11]]]
    asked = {"age": 4000.0, "at": services}
    worked = window_costs(part, edges, **asked)
    runs = 40_000
    drawn = window_costs(
        part, edges, **asked, method="simulate", mc_samples=runs, seed=9
    )
    spread = np.append(
        worked.standard_deviation, worked.total.standard_deviation
    )
    found = np.append(drawn.mean, drawn.total.mean)
    ref = np.append(worked.mean, worked.total.mean)
    assert np.all(np.abs(found - ref) < 4.0 * spread / np.sqrt(runs))


@pytest.mark.parametrize(
    "more, price", [({}, 17000.0), ({"imperfect_repair": IN_PLACE}, 12000.0)]
)
def test_what_a_failure_costs(more, price):
    """A repair in place takes no new gearbox, so none is charged: as the
    plan's diagram has it."""
    prices = Prices(repair=12000.0, replace=5000.0)
    plan = UnitPlan(LIFE, "instant", prices=prices, **more)
    found = forecast(plan, Restoration(q=0.6), age=0.0)
    assert found.expected_cost == pytest.approx(
        price * found.expected_failures, rel=1e-12
    )
    total = task_value(
        SERVICE,
        Services(plan, Restoration(q=0.6)),
        YEAR,
        mc_samples=50,
        seed=1,
    ).total
    assert total["failures_with"] > 0.0
    assert total["cost_with"] - 3 * 800.0 == pytest.approx(
        price * total["failures_with"], rel=1e-9
    )


def test_a_fitted_process_restores_by_its_own_factor():
    """A surpyval Kijima fit says the factor of its model."""
    process = GeneralizedRenewal.from_params(
        [SCALE, SHAPE], 0.6, kijima="ii", dist=surv.Weibull
    )
    found = forecast(gearbox(), Restoration(process=process))
    ref = forecast(gearbox(), Restoration(q=0.6))
    assert np.array_equal(found.expected_failures, ref.expected_failures)


# ------------------------------------------------------------ on the calendar


def test_a_service_on_a_day_the_gearbox_stands():
    """On weekday shifts the gearbox ages only as it runs, and a service on
    a Sunday, the last of a month, finds it as Friday left it."""
    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2028-01-01"
    )
    task = Task("service", every=Recurrence.on(["2027-01-31", "2027-05-05"]))
    # 21 weekdays in January, 20 in February, 23 in March, 22 in April, and
    # two in May before the 5th.
    services = [16.0 * 21, 16.0 * (21 + 20 + 23 + 22 + 2)]
    ends = np.asarray(
        usage.model_time(list(forecast(gearbox(), None).ends)), float
    )
    assert ends[0] == services[0]
    found = forecast(
        gearbox(imperfect_repair=IN_PLACE),
        Restoration(q=0.6),
        usage,
        task=task,
    )
    running, _ = lived(4000.0, ends, services=services)
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )
    # February's gearbox is the younger for it.
    assert found.expected_failures[1] < 0.5 * found.expected_failures[0]


def test_a_life_counted_in_starts():
    """A gearbox its starts wear, two a day: read from its own meter."""
    two = [("Mon-Sun", "06:00", "10:00"), ("Mon-Sun", "14:00", "18:00")]
    usage = DutyPlan(Shifts(two)).forecast("2027-01-01", "2028-01-01")
    life = surv.Weibull.from_params([SCALE / 12.0, SHAPE])
    found = forecast(
        gearbox(life, imperfect_repair=IN_PLACE),
        Restoration(q=0.6),
        usage,
        age=4000.0 / 12.0,
        unit="starts",
    )
    # Two starts a day of a life in 730 are its hours of a life in 8,760.
    running, _ = lived(4000.0, MONTHS)
    assert found.unit == "starts"
    assert np.cumsum(found.expected_failures) == pytest.approx(
        running, rel=1e-12
    )


def test_present_values():
    """Repaired in place, the present value is an integral of its hazard;
    its range is that of the runs."""
    plan = gearbox(imperfect_repair=IN_PLACE)
    found = forecast(
        plan, Restoration(q=0.6), discount=0.07, seed=5, mc_samples=20_000
    )
    x, w = np.polynomial.legendre.leggauss(40)
    edges = np.array([0.0, *SERVICES, MONTHS[-1]])
    npv = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        times = (a + b) / 2.0 + (b - a) / 2.0 * x
        _, ages = lived(4000.0, times)
        rate = SHAPE / SCALE * (ages / SCALE) ** (SHAPE - 1.0)
        worth = 1.07 ** (-times / 24.0 / 365.25)
        npv += (b - a) / 2.0 * float(np.sum(w * rate * worth)) * 12000.0
    assert found.npv == pytest.approx(npv, rel=1e-9)
    assert found.expected_npv.sum() == pytest.approx(found.npv, rel=1e-12)
    # None with chance 0.405, so nothing at the low end; the high end is
    # three failures', each worth 0.935 to 1 of its price.
    assert found.total["npv_low"] == 0.0
    assert 3 * 0.935 * 12000.0 < found.total["npv_high"] < 36000.0
    # Replaced instead, over the same runs of the diagram.
    found = forecast(
        gearbox(), Restoration(q=0.6), discount=0.07, seed=5, period="quarter"
    )
    value = task_value(
        SERVICE,
        Services(gearbox(), Restoration(q=0.6)),
        YEAR,
        age=4000.0,
        period="quarter",
        discount=0.07,
        mc_samples=4000,
        seed=67,
    )
    assert found.npv < found.total["expected_cost"]
    own = float(np.sum(value.failures_with)) / found.total["expected_failures"]
    assert abs(own - 1.0) < 0.1


# ------------------------------------------------------------------ refusals


def test_refusals():
    slow = surv.Exponential.from_params([0.1])
    wear = np.tile([1.0, 2.0], 20)
    ages = LIFE.qf((np.arange(40) + 0.5) / 40.0) / wear**0.5
    by_wear = surv.WeibullPH.fit(ages, Z=wear[:, None])
    effect = Restoration(q=0.6)
    simulates = r"task_value\(task, Services\(plan, effect\), usage\)"

    def refused(plan, effect, match, error=NotImplementedError):
        with pytest.raises(error, match=match):
            forecast(plan, effect)

    with pytest.raises(TypeError, match="the task that services it"):
        failures_by_period(Services(gearbox(), effect), YEAR)
    with pytest.raises(TypeError, match="Services\\(plan, effect\\)"):
        failures_by_period(gearbox(), YEAR, task=SERVICE)
    with pytest.raises(ValueError, match="need its plan"):
        failures_by_period(Services(), YEAR, task=SERVICE)
    with pytest.raises(ValueError, match="no planned replacements"):
        forecast(gearbox(), effect, every=500.0, resets=True)
    with pytest.raises(NotImplementedError, match=r"\(task, Services"):
        forecast(gearbox(), effect, discount=0.07, for_ever=True)
    refused(UnitPlan(LIFE, "instant"), effect, "price of one", ValueError)
    refused(
        UnitPlan(LIFE, slow, prices=Prices(repair=1.0)),
        effect,
        f"repairs take time.*{simulates}",
    )
    refused(gearbox(duty=0.5), effect, f"holds 'duty' too.*{simulates}")
    refused(
        gearbox(price=surv.LogNormal.from_params([9.0, 0.5])),
        effect,
        f"drawn afresh.*{simulates}",
    )
    refused(
        gearbox(),
        Condition(by_wear, fresh=[1.0], stale=[2.0], lasts=500.0),
        f"fitted condition.*{simulates}",
    )
    # What it does not follow from an age, nor does the simulation.
    new = "a unit new at the start"
    refused(
        gearbox(),
        Restoration(q=0.6, replace_every=4),
        f"Every 4 services.*{new}",
    )
    refused(
        gearbox(imperfect_repair=ImperfectRepair(q=0.5)),
        effect,
        f"restore the unit partly.*{new}",
    )
    refused(
        gearbox(imperfect_repair=ImperfectRepair(q=1.0, replace_after=3)),
        effect,
        f"replace it in the end.*{new}",
    )
    refused(
        gearbox(imperfect_repair=IN_PLACE),
        Restoration(q=0.6, model="kijima1"),
        f"Kijima I.*{new}",
    )
    # With no effect there is nothing to simulate but the plan itself.
    refused(
        UnitPlan(LIFE, slow, prices=Prices(repair=1.0)),
        None,
        "events_by_period of the plan's diagram",
    )
    refused(
        gearbox(tasks=(Inspection(interval=500.0),)),
        None,
        "holds 'inspection' too.*events_by_period",
    )
    # Past the end of its life, a repair in place is no repair.
    ends = surv.Uniform.from_params([0.0, 6000.0])
    with pytest.raises(ValueError, match="without end"):
        forecast(
            gearbox(ends, imperfect_repair=IN_PLACE), effect, unit="hours"
        )


def test_a_month_with_hardly_a_chance_of_a_failure_keeps_its_digits():
    # New, a steep life fails in its first months with chances down to the
    # least the standard speaks of: exp of minus the hazard run through.
    steep = surv.Weibull.from_params([30_000.0, 9.0])
    found = failures_by_period(NonRepairable(steep), YEAR, "month")
    running = (MONTHS / 30_000.0) ** 9.0
    right = -np.expm1(-running)
    assert right[0] < 1e-14 and np.any((right > 1e-12) & (right < 1e-9))
    assert found.probability == pytest.approx(right, rel=1e-9, abs=0.0)
    each = -np.expm1(-np.diff(running, prepend=0.0))
    plan = gearbox(steep, imperfect_repair=IN_PLACE)
    serviced = forecast(plan, Restoration(q=1.0), age=0.0)
    assert serviced.probability_in_period == pytest.approx(
        each, rel=1e-9, abs=0.0
    )


def test_the_months_after_a_service_that_leaves_it_as_new():
    # Its failures so far are thousands of millions of times those of its
    # first months from new, which are the hazard it runs through in them.
    steep = surv.Weibull.from_params([4_000.0, 12.0])
    plan = gearbox(steep, imperfect_repair=IN_PLACE)
    found = forecast(plan, Restoration(q=0.0), discount=0.0)
    run = found.expected_failures
    assert run[:3].sum() > 10.0
    for k, days in ((3, (30, 31)), (6, (31, 31)), (9, (31, 30))):
        ends = 24.0 * np.cumsum([0, *days])
        right = np.diff((ends / 4_000.0) ** 12.0)
        assert right[0] < 1e-8
        assert run[k : k + 2] == pytest.approx(right, rel=1e-9, abs=0.0)
        assert found.probability_in_period[k] == pytest.approx(
            -np.expm1(-right[0]), rel=1e-9, abs=0.0
        )
