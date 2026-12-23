"""What a service that takes some of a unit's age away is worth, worked out
(UC-112 of the schedule README): ``task_value(task, Services(plan,
Restoration(...)), usage)`` where no runs are asked for."""

from datetime import date

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import NodeState, NonRepairable
from repyability.maintenance import (
    ImperfectRepair,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.maintenance._serviced_counts import (
    ServicesAt,
    expected_serviced,
)
from repyability.schedule import (
    DutyPlan,
    HazardRatio,
    Rate,
    Recurrence,
    Replaces,
    Services,
    Shifts,
    Task,
    UsageForecast,
    events_by_period,
    failures_by_period,
    task_value,
)

ETA, BETA, FAILURE, SERVICE = 8760.0, 3.0, 12000.0, 800.0
LIFE = surv.Weibull.from_params([ETA, BETA])
IN_PLACE = ImperfectRepair(model="kijima2", q=1.0)
YEAR = UsageForecast.calendar("2027-01-01", "2028-01-01")
USAGES = {
    "round the clock": YEAR,
    "shifts": DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2028-01-01"
    ),
    "12 hours a day": DutyPlan(Rate(12.0, "day")).forecast(
        "2027-01-01", "2028-01-01"
    ),
}
#: The z of the default 90% two-sided interval.
Z90 = 1.6448536269514722


def gearbox(imperfect_repair=None, repair="instant", prices=None, **terms):
    terms.setdefault("life", LIFE)
    return UnitPlan(
        repair=repair,
        prices=prices or Prices(repair=FAILURE),
        imperfect_repair=imperfect_repair,
        **terms,
    )


def every(months, first=None):
    """A service every so many months from 1 January, which is not one (or
    from ``first``, which is)."""
    if first is None:
        return Task(
            "service",
            every=Recurrence.every(months, "months", "2027-01-01"),
            cost=SERVICE,
            last_done="2027-01-01",
        )
    return Task(
        "service",
        every=Recurrence.every(months, "months", first),
        cost=SERVICE,
    )


def value(effect, plan, task, usage=YEAR, **kwargs):
    kwargs.setdefault("period", "quarter")
    return task_value(task, Services(plan, effect), usage, **kwargs)


def H(x):
    return (np.asarray(x, float) / ETA) ** BETA


def hours(months):
    """The first of each month after every so many of them, in hours from 1
    January 2027, and the year's end."""
    firsts = [date(2027, m, 1) for m in range(1 + months, 13, months)]
    days = [(d - date(2027, 1, 1)).days for d in firsts]
    return 24.0 * np.array([*days, 365.0])


def aged(age, stops, keeps):
    """The stretches of a unit's year: when each starts and ends, and its
    age as it starts, the service at each stop but the last keeping
    ``keeps`` of it."""
    at = 0.0
    for stop in stops:
        yield at, stop, age
        age, at = keeps * (age + stop - at), stop


# -- the hand-worked gearbox --------------------------------------------------

#: By the months between services: the failures of a gearbox that a failure
#: replaces, and the services' worth, plain and at 7% (a chain by the half
#: day the gearbox in service was put in, its step's error extrapolated).
BY_HAND = {
    1: (0.18524, 2764.91, 2628.52),
    2: (0.45006, 4387.14, 4195.94),
    3: (0.66486, 3409.45, 3260.02),
    4: (0.81298, 2432.04, 2324.40),
    6: (0.98333, 1187.86, 1133.71),
}


@pytest.mark.parametrize("months", BY_HAND)
def test_uc112_repaired_in_place(months):
    effect, stops = Restoration(q=0.6), hours(months)
    plain = value(effect, gearbox(IN_PLACE), every(months), age=4000.0)
    assert (plain.method, plain.seed, plain.precision) == ("exact", None, 0.0)
    stretches = list(aged(4000.0, stops, 0.6))
    fails = sum(H(v + b - a) - H(v) for a, b, v in stretches)
    never = H(12760.0) - H(4000.0)
    assert plain.total["failures_with"] == pytest.approx(fails, rel=1e-12)
    assert plain.total["failures_without"] == pytest.approx(never, rel=1e-12)
    assert plain.total["failures_avoided"] == pytest.approx(
        never - fails, rel=1e-12
    )
    services = stops[:-1]
    assert plain.total["value"] == pytest.approx(
        FAILURE * (never - fails) - SERVICE * services.size, rel=1e-12
    )
    # At 7%, each moment's hazard is discounted from then.
    force = np.log(1.07) / (365.25 * 24.0)

    def cost(stretches):
        return FAILURE * sum(
            quad(
                lambda t: (BETA / ETA)
                * ((v + t - a) / ETA) ** (BETA - 1.0)
                * np.exp(-force * t),
                a,
                b,
                epsabs=1e-13,
            )[0]
            for a, b, v in stretches
        )

    spent = SERVICE * float(np.sum(np.exp(-force * services)))
    now = value(
        effect, gearbox(IN_PLACE), every(months), age=4000.0, discount=0.07
    )
    expected = cost([(0.0, 8760.0, 4000.0)]) - cost(stretches) - spent
    assert abs(now.total["value"] - expected) <= now.precision + 1e-6
    assert now.precision < 0.01
    assert now.total["task_cost"] == pytest.approx(spent, rel=1e-12)
    # The notes say what is discounted: the failures' costs as well.
    assert "A failure's expected cost is discounted" in " ".join(now.notes)


@pytest.mark.parametrize("months", BY_HAND)
def test_uc112_a_new_gearbox(months):
    fails, plain, discounted = BY_HAND[months]
    effect = Restoration(q=0.6)
    worth = value(effect, gearbox(), every(months), age=4000.0)
    assert (worth.method, worth.seed) == ("exact", None)
    assert worth.value_lower is None and "value_lower" not in worth.total
    assert worth.total["failures_with"] == pytest.approx(fails, abs=6e-6)
    assert worth.total["failures_without"] == pytest.approx(1.148985, abs=6e-7)
    assert abs(worth.total["value"] - plain) < 0.01
    assert worth.precision < 0.01
    assert worth.value.sum() == pytest.approx(worth.total["value"], rel=1e-12)
    now = value(effect, gearbox(), every(months), age=4000.0, discount=0.07)
    assert abs(now.total["value"] - discounted) < now.precision + 0.01
    assert now.precision < 0.5


def test_as_new_is_a_replacement():
    # A service that leaves the gearbox as new, and a failure a new one:
    # UC-50's replacement on the dates, period by period.
    part = NonRepairable(LIFE, unplanned_cost=FAILURE)
    kwargs = {"age": 4000.0, "period": "quarter", "discount": 0.07}
    exact = task_value(every(3), Replaces(part), YEAR, **kwargs)
    worth = value(Restoration(q=0.0), gearbox(), every(3), **kwargs)
    assert worth.method == "exact"
    assert worth.total["value"] == pytest.approx(
        exact.total["value"], abs=worth.precision + exact.precision
    )
    np.testing.assert_allclose(
        worth.failures_with, exact.failures_with, rtol=1e-4
    )


def test_each_week_s_failures_in_closed_form():
    """A gearbox whose life has two stages, each exponential, replaced by a
    new one at each failure: ``M(t) = x / 2 - (1 - exp(-2 x)) / 4`` failures
    by ``t``, ``x`` the stages' lengths in it. A service that leaves it as
    new starts it again. (Most weeks end between the points it is worked out
    at, and were read off a line between them: up to 0.3% off.)"""
    stage = 1500.0
    life = surv.Gamma.from_params([2.0, 1.0 / stage])

    def failures(t):
        x = np.maximum(t, 0.0) / stage
        return 0.5 * x + 0.25 * np.expm1(-2.0 * x)

    worth = value(
        Restoration(q=0.0), gearbox(life=life), every(3), period="week"
    )
    start = worth.starts[0]
    ends = np.array(
        [(end - start).total_seconds() / 3600.0 for end in worth.ends]
    )
    services = np.append(0.0, hours(3)[:-1])
    lasted = np.diff(np.append(services, np.inf))
    since = np.subtract.outer(ends, services)
    by = failures(np.minimum(since, lasted)).sum(axis=1)
    for got, right in (
        (worth.failures_with, by),
        (worth.failures_without, failures(ends)),
    ):
        each = np.diff(right, prepend=0.0)
        assert got == pytest.approx(each, rel=1e-6)


def test_the_failures_by_a_time_do_not_depend_on_the_window():
    """Of a unit serviced so that it keeps some of its age: worked out to
    any time inside a window, and in the window that ends then."""
    part = NonRepairable(LIFE, unplanned_cost=FAILURE)
    services = ServicesAt((1000.0, 3000.0, 6500.0), q=0.6)
    year = expected_serviced(part, 2500.0, services, 8760.0)
    for t in (700.0, 1234.5, 4321.0, 8000.0):
        alone = expected_serviced(part, 2500.0, services, t)
        assert year.failures(t) == pytest.approx(
            float(alone.failures(t)), rel=1e-7
        )


# -- against the simulation of the same plan ----------------------------------


@pytest.mark.parametrize(
    "usage, plan, effect, first, age, seed",
    [
        ("round the clock", None, Restoration(q=0.6), None, 2500.0, 1),
        ("shifts", IN_PLACE, Restoration(q=1.3), None, 0.0, 2),
        (
            "shifts",
            None,
            Restoration(q=0.6, model="kijima1"),
            None,
            6000.0,
            3,
        ),
        ("12 hours a day", None, Restoration(to_age=3000.0), None, 0.0, 4),
        ("12 hours a day", IN_PLACE, Restoration(to_age=3000.0), None, 0.0, 5),
        # From the first day: the next service takes its share of the age
        # gained since then alone (Kijima I), and an age to restore to is
        # one for a unit new at the start too.
        (
            "round the clock",
            None,
            Restoration(q=0.5, model="kijima1"),
            "2027-01-01",
            8000.0,
            6,
        ),
        (
            "12 hours a day",
            None,
            Restoration(q=0.5, model="kijima1"),
            "2027-01-01",
            8000.0,
            7,
        ),
        ("shifts", None, Restoration(to_age=6000.0), "2027-01-01", 0.0, 8),
    ],
)
def test_against_the_runs(usage, plan, effect, first, age, seed):
    task, runs = every(3, first), 4000
    kwargs = {"usage": USAGES[usage], "age": age}
    exact = value(effect, gearbox(plan), task, **kwargs)
    assert exact.method == "exact"
    drawn = value(
        effect, gearbox(plan), task, mc_samples=runs, seed=seed, **kwargs
    )
    assert drawn.method == "simulated"
    lower, upper = drawn.total["value_lower"], drawn.total["value_upper"]
    error = (upper - lower) / (2.0 * Z90)
    assert abs(drawn.total["value"] - exact.total["value"]) < 4.0 * error
    for side in ("failures_with", "failures_without"):
        mean = exact.total[side]
        # (A count's variance is at most a Poisson count's, its mean.)
        assert abs(drawn.total[side] - mean) < 4.0 * np.sqrt(mean / runs), side


# -- a service on the forecast's first day ------------------------------------


@pytest.mark.parametrize(
    "effect, left",
    [
        (Restoration(q=0.5), 2000.0),
        (Restoration(to_age=1000.0), 1000.0),
        (Restoration(q=0.0), 0.0),
    ],
)
def test_a_service_on_the_first_day(effect, left):
    # Serviced on 1 January and 1 July, repaired in place: the hazard from
    # what the first leaves, and from what the second does.
    worth = value(
        effect, gearbox(IN_PLACE), every(6, "2027-01-01"), age=4000.0
    )
    assert [str(d) for d in worth.dates] == ["2027-01-01", "2027-07-01"]
    half = 4344.0
    then = left if effect.to_age else effect.q * (left + half)
    fails = H(left + half) - H(left) + H(then + 8760.0 - half) - H(then)
    assert worth.method == "exact"
    assert worth.total["failures_with"] == pytest.approx(fails, rel=1e-12)
    assert worth.total["failures_without"] == pytest.approx(
        H(12760.0) - H(4000.0), rel=1e-12
    )


@pytest.mark.parametrize("repair", ["instant", "a day"])
@pytest.mark.parametrize("age", [0.0, 4000.0])
def test_and_none_after_it(age, repair):
    # The one service leaves the unit 1,000 h old, new or not, and nothing
    # more is done: it fails as one of that age left alone, whatever its
    # repairs take.
    task = Task("service", every=Recurrence.on(["2027-01-01"]), cost=SERVICE)
    plan = gearbox()
    if repair == "a day":
        plan = gearbox(repair=surv.ExactEventTime.from_params([24.0]))
    worth = value(Restoration(to_age=1000.0), plan, task, age=age)
    assert worth.method == ("exact" if repair == "instant" else "simulated")

    def left_alone(age):
        state = {plan.NODE: NodeState(age=age)} if age else None
        found = events_by_period(plan.diagram(), YEAR, "year", state=state)
        return float(found.events.system_failures.sum())

    for side, start in (("failures_with", 1000.0), ("failures_without", age)):
        mean = left_alone(start)
        near = 1e-3 if repair == "instant" else 4.0 * np.sqrt(mean / 4000)
        assert abs(worth.total[side] - mean) < near, side


def test_what_the_first_day_cannot_say():
    # One of the three services after which the gearbox is replaced has been
    # done by then, which the start says nothing of.
    effect = Restoration(q=0.6, replace_every=3)
    with pytest.raises(NotImplementedError, match="start the forecast after"):
        value(effect, gearbox(), every(3, "2027-01-01"), seed=1)
    late = value(effect, gearbox(), every(3), seed=1, mc_samples=50)
    assert late.method == "simulated"


# -- what is worked out and what is simulated ---------------------------------


@pytest.mark.parametrize(
    "effect, plan",
    [
        (Restoration(q=0.6), {"repair": surv.Exponential.from_params([0.05])}),
        (
            Restoration(q=0.6),
            {"imperfect_repair": ImperfectRepair(model="kijima2", q=0.5)},
        ),
        (
            Restoration(q=0.6),
            {"imperfect_repair": ImperfectRepair(q=1.0, replace_after=2)},
        ),
        (
            Restoration(q=0.6),
            {"prices": Prices(repair=surv.Uniform.from_params([1e4, 1.4e4]))},
        ),
        (Restoration(q=0.6, replace_every=2), {}),
        (
            Restoration(q=0.6, model="kijima1"),
            {"imperfect_repair": IN_PLACE},
        ),
        (Restoration(q=0.6), {"retire_at": 5000.0}),
        (Restoration(q=0.6), {"escalation": 1e-6}),
        (Restoration(q=0.6), {"duty": 0.5}),
    ],
)
def test_what_is_still_simulated(monkeypatch, effect, plan):
    # What UC-106 refuses to work out: the runs are its only answer.
    from repyability.schedule import _service

    monkeypatch.setattr(_service, "MC_SAMPLES", 40)
    unit = gearbox(**plan)
    with pytest.raises(NotImplementedError):
        failures_by_period(Services(unit, effect), YEAR, "year", task=every(3))
    worth = value(effect, unit, every(3), discount=0.07)
    assert (worth.method, worth.n_simulations) == ("simulated", 40)
    assert isinstance(worth.seed, int)
    assert worth.total["value_lower"] < worth.total["value_upper"]
    assert not any("worked out" in note for note in worth.notes)


@pytest.mark.parametrize("salvage", [3000.0, lambda age: 3000.0 - age / 10.0])
def test_a_plan_that_is_sold_at_the_end(salvage, monkeypatch):
    # Its salvage is in both sides, and differs between them where it goes
    # by the gearbox's age: the runs follow it, asked for or not.
    from repyability.schedule import _service

    monkeypatch.setattr(_service, "MC_SAMPLES", 40)
    asked = value(Restoration(q=0.6), gearbox(salvage=salvage), every(3))
    assert (asked.method, asked.n_simulations) == ("simulated", 40)
    worth = value(
        Restoration(q=0.6),
        gearbox(salvage=salvage),
        every(3),
        mc_samples=200,
        seed=1,
    )
    assert worth.method == "simulated"
    plain = value(
        Restoration(q=0.6), gearbox(), every(3), mc_samples=200, seed=1
    )
    if callable(salvage):
        # Serviced, the gearbox is younger at the end, and sells for more.
        assert worth.total["value"] > plain.total["value"]
        with pytest.raises(NotImplementedError, match="salvage goes by"):
            value(
                HazardRatio(2.0, overdue_after=2208.0),
                gearbox(salvage=salvage),
                every(3),
            )
        return
    assert worth.total["with_task"] == pytest.approx(
        plain.total["with_task"] - 3000.0, rel=1e-12
    )
    assert worth.total["value"] == pytest.approx(
        plain.total["value"], rel=1e-9
    )
    # A hazard ratio leaves a fixed one out of both sides, and says so.
    late = value(
        HazardRatio(2.0, overdue_after=2208.0),
        gearbox(salvage=salvage),
        every(3),
    )
    assert any("left out: the plan's salvage" in n for n in late.notes)


def test_more_services_than_are_worked_out(monkeypatch):
    from repyability.maintenance import _serviced_counts
    from repyability.schedule import _service

    monkeypatch.setattr(_service, "MC_SAMPLES", 40)
    monkeypatch.setattr(_serviced_counts, "MAX_SERVICES", 3)
    assert value(Restoration(q=0.6), gearbox(), every(3)).method == "exact"
    many = value(Restoration(q=0.6), gearbox(), every(2))
    assert many.method == "simulated"


def test_asking_for_runs():
    # Runs or a seed ask for the simulation, whose answer is what it was
    # when nothing else was offered (0.21's here); the notes say what else
    # is.
    effect = Restoration(q=0.6)
    one = value(effect, gearbox(), every(3), mc_samples=200, seed=5)
    assert (one.method, one.seed, one.n_simulations) == ("simulated", 5, 200)
    assert one.total["value"] == 2280.0
    assert any("neither mc_samples nor seed" in note for note in one.notes)
    drawn = value(effect, gearbox(), every(3), mc_samples=50)
    assert drawn.method == "simulated" and isinstance(drawn.seed, int)
    assert value(effect, gearbox(), every(3)).method == "exact"
    # A gearbox repaired in place that is old at the start has no runs.
    old = {"plan": gearbox(IN_PLACE), "task": every(3), "age": 4000.0}
    with pytest.raises(NotImplementedError, match="neither mc_samples nor"):
        value(effect, seed=1, **old)
    assert value(effect, **old).method == "exact"


def test_a_unit_dead_on_arrival():
    # Three in ten new units fail as they are put in, one after another: in
    # the runs and in the sums alike.
    life = surv.Weibull.from_params([3000.0, 2.0], f0=0.3)
    plan, runs = gearbox(life=life), 1000
    worth = value(
        Restoration(q=0.6), plan, every(3), seed=1, mc_samples=runs, age=2000.0
    )
    never = NonRepairable(life, unplanned_cost=1.0).failures(8760.0, 2000.0)
    # (Each failure brings 1 / 0.7 of them on average: Var = 10 / 7 more.)
    error = np.sqrt(10.0 / 7.0 * never.expected_failures / runs)
    drawn = worth.total["failures_without"]
    assert abs(drawn - never.expected_failures) < 4.0 * error
    summed = value(Restoration(q=0.6), plan, every(3), seed=None, age=2000.0)
    assert summed.method == "exact"
    assert summed.total["failures_without"] == pytest.approx(
        never.expected_failures, rel=1e-6
    )
    kept = summed.total["failures_with"]
    error = np.sqrt(10.0 / 7.0 * kept / runs)
    assert abs(worth.total["failures_with"] - kept) < 4.0 * error
    # Overdue changes nothing for a hazard ratio of next to 1; and a unit new
    # at the start brings 3 / 7 more.
    alike = HazardRatio(1.0 + 1e-9, overdue_after=2208.0)
    new = value(alike, plan, every(3)).total["failures_with"]
    each = NonRepairable(life, unplanned_cost=1.0).failures(8760.0)
    assert new == pytest.approx(each.expected_failures, rel=1e-6)
